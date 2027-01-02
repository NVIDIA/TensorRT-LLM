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

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Optional

import numpy as np

from tensorrt_llm import logger
from tensorrt_llm._torch.disaggregation.base.region import (
    MemRegionGroup,
    RegionMapperBase,
    SpecRegion,
    SpecRegionPair,
)
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
from tensorrt_llm._torch.disaggregation.resource.dkv import dkv_helix_shares_pages
from tensorrt_llm._torch.disaggregation.resource.page import (
    AttentionLayerGroup,
    CacheKind,
    KVCachePageTable,
    MapperKind,
    PoolView,
)
from tensorrt_llm._torch.disaggregation.resource.utils import (
    find_rank_overlap,
    find_replicated_role_mismatch,
    get_layer_to_layer_group,
    is_standalone_draft_group,
)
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
    overlap happens through the per-layer offsets, and fan-in routing (one
    owning sender per destination) is decided upstream by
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

    Fine-grained mapping when head counts or TP/DP partitioning differ.
    Split layers into per-head (or contiguous-heads) fragments and map them individually.
    Handles kv_factor (e.g., key+value duplication) and TP/DP head offsets.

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
    """

    def __init__(
        self,
        *,
        src_layer_offsets: "Sequence[int] | np.ndarray",
        dst_layer_offsets: "Sequence[int] | np.ndarray",
        self_ri: RankInfo,
        peer_ri: RankInfo,
        self_bytes_per_layer: int,
        peer_bytes_per_layer: int,
        self_buffers_per_layer: int,
        peer_buffers_per_layer: int,
        self_kv_heads: int,
        peer_kv_heads: int,
    ):
        self._ri = self_ri
        self._peer_ri = peer_ri

        self_tp_per_dp = self_ri.tp_size_per_dp_group
        peer_tp_per_dp = peer_ri.tp_size_per_dp_group
        self_tp_rank = self_ri.tp_rank
        peer_tp_rank = peer_ri.tp_rank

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
        bytes_per_head = self._bytes_per_head(src_buffer_bytes, self_kv_heads, side="local")
        peer_bytes_per_head = self._bytes_per_head(dst_buffer_bytes, peer_kv_heads, side="peer")
        if bytes_per_head != peer_bytes_per_head:
            raise ValueError(
                f"HND bytes per head mismatch: local={bytes_per_head}, peer={peer_bytes_per_head}"
            )
        self._bytes_cont_heads = min(self_kv_heads, peer_kv_heads) * bytes_per_head

        self._src_head_off, self._dst_head_off = self._compute_head_offsets(
            self_tp_per_dp,
            peer_tp_per_dp,
            self_tp_rank,
            peer_tp_rank,
            self_kv_heads=self_kv_heads,
            peer_kv_heads=peer_kv_heads,
            bytes_per_head=bytes_per_head,
        )

        # Pre-compute flat 1D offset arrays: one fragment per (layer, buffer)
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
            head_offset=self._src_head_off,
        )
        self._dst_flat_offsets = self._build_flat_offsets(
            layer_offsets=dst_offsets,
            buffers_per_layer=peer_buffers_per_layer,
            buffer_bytes=dst_buffer_bytes,
            head_offset=self._dst_head_off,
        )

    @staticmethod
    def _build_flat_offsets(
        *,
        layer_offsets: np.ndarray,
        buffers_per_layer: int,
        buffer_bytes: int,
        head_offset: int,
    ) -> np.ndarray:
        buffer_indices = np.arange(buffers_per_layer, dtype=np.int64)
        return (
            layer_offsets[:, None] + buffer_bytes * buffer_indices[None, :] + head_offset
        ).ravel()

    @nvtx_range("HNDHeadMismatchMapper.map")
    def map(self, src_regions: SpecRegion, dst_regions: SpecRegion) -> SpecRegionPair:
        src_group = src_regions.memory
        dst_group = dst_regions.memory
        assert src_group.ptrs.size == dst_group.ptrs.size, (
            f"Number of regions of src({src_group.ptrs.size}) and dst({dst_group.ptrs.size}) must match"
        )
        # np.add.outer(ptrs, offsets) produces every (base + offset) combination:
        #   shape (n_blocks, transfer_layers * kv_factor)
        # .ravel() flattens in C-order: for each block, emit all layer×kv fragments.
        # This is equivalent to the original 3D broadcast + ravel, but the per-(layer,kv)
        # offsets are pre-computed in __init__ so map() does a single vectorized add.
        all_src_ptrs = np.add.outer(src_group.ptrs, self._src_flat_offsets).ravel()
        all_dst_ptrs = np.add.outer(dst_group.ptrs, self._dst_flat_offsets).ravel()
        new_src = MemRegionGroup(ptrs=all_src_ptrs, bytes_per_region=self._bytes_cont_heads)
        new_dst = MemRegionGroup(ptrs=all_dst_ptrs, bytes_per_region=self._bytes_cont_heads)
        return SpecRegionPair(
            src=SpecRegion(memory=new_src, spec=src_regions.spec),
            dst=SpecRegion(memory=new_dst, spec=dst_regions.spec),
        )

    @staticmethod
    def head_range_indices(
        self_tp_per_dp: int,
        peer_tp_per_dp: int,
        self_tp_rank: int,
        peer_tp_rank: int,
        self_kv_heads: int,
        peer_kv_heads: int,
    ) -> tuple[int, int]:
        """(local, peer) first head of the one contiguous head range copied per K/V buffer.

        The range holds ``min(self_kv_heads, peer_kv_heads)`` heads. Raises ``ValueError``
        when it would leave either side's ``[0, kv_heads)``: the copy would read or write
        past that side's K/V buffer.
        """
        src_head_idx = dst_head_idx = 0
        if self_tp_per_dp != peer_tp_per_dp:
            # total_unique = total KV heads in model; head_idx via integer division
            # handles head duplication (total_kv_heads < tp_per_dp) correctly.
            if self_tp_per_dp < peer_tp_per_dp:
                total_unique = self_kv_heads * self_tp_per_dp
                src_head_idx = (peer_tp_rank * total_unique) // peer_tp_per_dp % self_kv_heads
            else:
                total_unique = peer_kv_heads * peer_tp_per_dp
                dst_head_idx = (self_tp_rank * total_unique) // self_tp_per_dp % peer_kv_heads
        heads = min(self_kv_heads, peer_kv_heads)
        for side, first, kv_heads in (
            ("local", src_head_idx, self_kv_heads),
            ("peer", dst_head_idx, peer_kv_heads),
        ):
            if first + heads > kv_heads:
                raise ValueError(
                    f"KV head range [{first}, {first + heads}) leaves the {side} side's "
                    f"{kv_heads} KV heads (local tp_per_dp={self_tp_per_dp} rank={self_tp_rank} "
                    f"heads={self_kv_heads}, peer tp_per_dp={peer_tp_per_dp} rank={peer_tp_rank} "
                    f"heads={peer_kv_heads})"
                )
        return src_head_idx, dst_head_idx

    @staticmethod
    def _compute_head_offsets(
        self_tp_per_dp: int,
        peer_tp_per_dp: int,
        self_tp_rank: int,
        peer_tp_rank: int,
        self_kv_heads: int,
        peer_kv_heads: int,
        bytes_per_head: int,
    ) -> tuple[int, int]:
        src_head_idx, dst_head_idx = HNDHeadMismatchMapper.head_range_indices(
            self_tp_per_dp, peer_tp_per_dp, self_tp_rank, peer_tp_rank, self_kv_heads, peer_kv_heads
        )
        return src_head_idx * bytes_per_head, dst_head_idx * bytes_per_head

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


class NHDHeadMismatchMapper(HNDHeadMismatchMapper):
    """Map heterogeneous KV heads stored token-major as ``[N, H, D]``.

    ``HNDHeadMismatchMapper`` selects one contiguous head range per K/V buffer,
    which is correct for HND storage. In NHD storage, the selected head range
    is contiguous only within one token, so this mapper emits one fragment per
    ``(layer, K/V, token)``. Only offset precomputation differs from the
    parent; the inherited :meth:`map` consumes ``_src_flat_offsets``,
    ``_dst_flat_offsets``, and ``_bytes_cont_heads``.
    """

    def __init__(
        self,
        *,
        src_layer_offsets: Sequence[int] | np.ndarray,
        dst_layer_offsets: Sequence[int] | np.ndarray,
        self_ri: RankInfo,
        peer_ri: RankInfo,
        self_bytes_per_layer: int,
        peer_bytes_per_layer: int,
        self_buffers_per_layer: int,
        peer_buffers_per_layer: int,
        self_kv_heads: int,
        peer_kv_heads: int,
    ) -> None:
        # Deliberately do not call HNDHeadMismatchMapper.__init__: its offsets
        # assume HND-contiguous heads. Initialize the three attributes consumed
        # by the inherited map() with NHD token-granular geometry instead.
        self_tpb = self_ri.attention.tokens_per_block
        peer_tpb = peer_ri.attention.tokens_per_block
        if self_tpb != peer_tpb:
            raise ValueError(
                "NHDHeadMismatchMapper requires equal tokens_per_block; "
                f"local={self_tpb}, peer={peer_tpb}"
            )

        self_heads = self_kv_heads
        peer_heads = peer_kv_heads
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

        self_bytes_per_token_head = self._bytes_per_token_head(
            bytes_per_layer=self_bytes_per_layer,
            buffers_per_layer=self_buffers_per_layer,
            tokens_per_block=self_tpb,
            heads=self_heads,
        )
        peer_bytes_per_token_head = self._bytes_per_token_head(
            bytes_per_layer=peer_bytes_per_layer,
            buffers_per_layer=peer_buffers_per_layer,
            tokens_per_block=peer_tpb,
            heads=peer_heads,
        )
        if self_bytes_per_token_head != peer_bytes_per_token_head:
            raise ValueError(
                "NHD bytes per token/head mismatch: "
                f"local={self_bytes_per_token_head}, peer={peer_bytes_per_token_head}"
            )
        self._bytes_cont_heads = min(self_heads, peer_heads) * self_bytes_per_token_head

        src_head_off, dst_head_off = HNDHeadMismatchMapper._compute_head_offsets(
            self_ri.tp_size_per_dp_group,
            peer_ri.tp_size_per_dp_group,
            self_ri.tp_rank,
            peer_ri.tp_rank,
            self_kv_heads=self_heads,
            peer_kv_heads=peer_heads,
            bytes_per_head=self_bytes_per_token_head,
        )

        self._src_flat_offsets = self._build_flat_offsets(
            layer_offsets=src_offsets,
            buffers_per_layer=self_buffers_per_layer,
            tokens_per_block=self_tpb,
            heads=self_heads,
            bytes_per_token_head=self_bytes_per_token_head,
            head_offset=src_head_off,
        )
        self._dst_flat_offsets = self._build_flat_offsets(
            layer_offsets=dst_offsets,
            buffers_per_layer=peer_buffers_per_layer,
            tokens_per_block=peer_tpb,
            heads=peer_heads,
            bytes_per_token_head=peer_bytes_per_token_head,
            head_offset=dst_head_off,
        )

    @staticmethod
    def _bytes_per_token_head(
        *,
        bytes_per_layer: int,
        buffers_per_layer: int,
        tokens_per_block: int,
        heads: int,
    ) -> int:
        denominator = buffers_per_layer * tokens_per_block * heads
        if denominator <= 0 or bytes_per_layer % denominator != 0:
            raise ValueError(
                "NHD region geometry is not evenly divisible: "
                f"bytes_per_layer={bytes_per_layer}, "
                f"buffers_per_layer={buffers_per_layer}, "
                f"tokens_per_block={tokens_per_block}, kv_heads={heads}, "
                f"denominator={denominator}"
            )
        return bytes_per_layer // denominator

    @staticmethod
    def _build_flat_offsets(
        *,
        layer_offsets: np.ndarray,
        buffers_per_layer: int,
        tokens_per_block: int,
        heads: int,
        bytes_per_token_head: int,
        head_offset: int,
    ) -> np.ndarray:
        buffer_indices = np.arange(buffers_per_layer, dtype=np.int64)
        token_indices = np.arange(tokens_per_block, dtype=np.int64)
        token_bytes = heads * bytes_per_token_head
        buffer_bytes = tokens_per_block * token_bytes
        return (
            layer_offsets[:, None, None]
            + buffer_bytes * buffer_indices[None, :, None]
            + token_bytes * token_indices[None, None, :]
            + head_offset
        ).ravel()


class AttentionPolicy:
    def __init__(self, self_rank_info: RankInfo):
        self._ri = self_rank_info

    def should_send(
        self,
        peer_overlap,
        peer_rank_info,
        *,
        mapper_kind: Optional[MapperKind] = None,
        duplicate_head_factor: Optional[int] = None,
        layer_group: AttentionLayerGroup | None = None,
    ) -> "bool | None":
        """Route complete draft heads, distributed target pages or ordinary attention views.

        ``duplicate_head_factor`` is the sending-side factor of the matched
        view pair; the overlap's rank-wide factor is the default for callers
        without a view pair. REPLICATED views (index-key side caches) hold
        identical bytes on every TP rank, so they return None to defer to
        fan-in election instead.
        """
        if is_standalone_draft_group(layer_group):
            # Registration validates both head groups and their divisibility.
            assert self._ri.head_tp is not None and peer_rank_info.head_tp is not None
            size, rank = self._ri.head_tp
            peer_size, peer_rank = peer_rank_info.head_tp
            _, start, end = find_rank_overlap(size, peer_size, rank)
            return start <= peer_rank < end
        if self._ri.dkv_size > 1:
            return dkv_helix_shares_pages(
                self._ri.dkv_size, self._ri.tp_rank, peer_rank_info.cp_size, peer_rank_info.cp_rank
            )
        if mapper_kind == MapperKind.REPLICATED:
            return None
        dup = (
            peer_overlap.duplicate_head_factor
            if duplicate_head_factor is None
            else duplicate_head_factor
        )
        if dup <= 1:
            return True
        tp_rank = self._ri.tp_rank % self._ri.tp_size_per_dp_group
        return (peer_rank_info.dp_rank % dup) == (tp_rank % dup)

    def _tp_per_dp(self, ri: RankInfo) -> int:
        if getattr(ri.attention, "enable_attention_dp", False):
            return ri.tp_size // ri.dp_size
        return ri.tp_size

    def _fail_if(self, cond: bool, reason: str, **kv) -> bool:
        if not cond:
            return False
        details = ", ".join(f"{k}={v!r}" for k, v in kv.items())
        msg = f"AttentionPolicy: incompatible: {reason}" + (f"; {details}" if details else "")
        logger.warning("%s", msg)
        return True

    def _mismatch(self, field: str, local, peer) -> bool:
        return self._fail_if(
            local != peer, f"{field} mismatch", field=field, local=local, peer=peer
        )

    @staticmethod
    def _uses_exact_tpb_mapper(ri: RankInfo) -> bool:
        """NHD / replicated pools address bytes inside a block, so their
        geometry only lines up when both sides use the same tokens_per_block."""
        if ri.page_table is None:
            return False
        return any(
            pool_view.mapper_kind in (MapperKind.NHD, MapperKind.REPLICATED)
            for layer_group in ri.page_table.layer_groups
            for pool_view in getattr(layer_group, "pool_views", ())
        )

    def _tpb_check(self, local: int, peer: int, peer_ri: RankInfo) -> bool:
        if local == peer:
            return False
        if self._uses_exact_tpb_mapper(self._ri) or self._uses_exact_tpb_mapper(peer_ri):
            logger.warning(
                "AttentionPolicy: incompatible: tokens_per_block mismatch for "
                "NHD/replicated pools; local=%d peer=%d",
                local,
                peer,
            )
            return True
        larger, smaller = max(local, peer), min(local, peer)
        if larger % smaller != 0:
            logger.warning(
                "AttentionPolicy: incompatible: tokens_per_block not divisible; local=%d peer=%d",
                local,
                peer,
            )
            return True
        logger.warning(
            "AttentionPolicy: tokens_per_block mismatch (local=%d, peer=%d); "
            "KV transfer proceeds — ensure block boundaries align during transfer.",
            local,
            peer,
        )
        return False

    @staticmethod
    def validate_peer_compatible(
        self_page_table: Optional[KVCachePageTable],
        peer_page_table: Optional[KVCachePageTable],
        self_tokens_per_block: Optional[int] = None,
        peer_tokens_per_block: Optional[int] = None,
        role_mismatch_hint: Optional[Callable[[list[int]], Optional[str]]] = None,
    ) -> None:
        """Check the replicated roles and standalone draft storage of shared layers.

        Draft peers must agree on pool roles, head count, history window and bytes per token.
        Use each peer's physical page width to compare draft buffers.
        ``role_mismatch_hint`` maps the global layer ids of a draft layer whose pool roles
        differ to advice for the refusal, or to None.
        """
        differing = find_replicated_role_mismatch(self_page_table, peer_page_table, CacheKind.PAGED)
        if differing:
            raise ValueError(
                "AttentionPolicy.validate_peer_compatible: replicated roles differ on "
                f"overlapping layers: {differing}"
            )
        if self_page_table is None or peer_page_table is None:
            return
        local_layers = get_layer_to_layer_group(self_page_table, CacheKind.PAGED)
        peer_layers = get_layer_to_layer_group(peer_page_table, CacheKind.PAGED)
        checked = set()
        for layer in sorted(local_layers.keys() & peer_layers.keys()):
            pair = local_layers[layer], peer_layers[layer]
            if pair in checked:
                continue
            checked.add(pair)
            local = self_page_table.layer_groups[pair[0]]
            peer = peer_page_table.layer_groups[pair[1]]
            local_draft = is_standalone_draft_group(local)
            peer_draft = is_standalone_draft_group(peer)
            if not local_draft and not peer_draft:
                continue
            if not local_draft or not peer_draft:
                raise ValueError(
                    f"Attention peers disagree on standalone draft storage of layer {layer}"
                )
            # The roles of the views that the byte check below compares.
            local_roles = sorted(set(AttentionPolicy._draft_roles(local)))
            peer_roles = sorted(set(AttentionPolicy._draft_roles(peer)))
            if local_roles != peer_roles:
                hint = role_mismatch_hint([layer]) if role_mismatch_hint is not None else None
                raise ValueError(
                    f"Standalone draft peers hold layer {layer} under different pool roles "
                    f"(local {local_roles}, peer {peer_roles})" + (f". {hint}" if hint else "")
                )
            if local.total_kv_head_num != peer.total_kv_head_num:
                raise ValueError(
                    f"Standalone draft peers have different global KV head counts on layer "
                    f"{layer} (local {local.total_kv_head_num}, peer {peer.total_kv_head_num})"
                )
            if local.draft_window_size != peer.draft_window_size:
                raise ValueError(
                    f"Standalone draft peers keep different drafter history windows on layer "
                    f"{layer} (local {local.draft_window_size}, peer {peer.draft_window_size})"
                )
            if not self_tokens_per_block or not peer_tokens_per_block:
                raise ValueError("Standalone draft transfer requires both physical page widths")
            local_bytes = AttentionPolicy._draft_bytes_per_token(local, self_tokens_per_block)
            peer_bytes = AttentionPolicy._draft_bytes_per_token(peer, peer_tokens_per_block)
            if local_bytes != peer_bytes:
                raise ValueError(
                    f"Standalone draft peers store layer {layer} with different bytes "
                    f"per token (local {local_bytes}, peer {peer_bytes}). "
                    "Run the same drafter and draft KV dtype on the context and generation servers."
                )

    @staticmethod
    def _draft_roles(layer_group: AttentionLayerGroup) -> list[str]:
        """The pool roles of a standalone draft layer group's views that state their bytes."""
        return [
            "/".join(sorted(view.pool_role))
            for view in layer_group.pool_views
            if view.bytes_per_layer is not None
        ]

    @staticmethod
    def _draft_bytes_per_token(layer_group: AttentionLayerGroup, tokens_per_block: int) -> dict:
        """Bytes per token per KV head of each role's page in a standalone draft layer group."""
        denom = tokens_per_block * max(layer_group.kv_head_num_per_rank, 1)
        return {
            "/".join(sorted(view.pool_role)): view.bytes_per_layer / denom
            for view in layer_group.pool_views
            if view.bytes_per_layer is not None
        }

    @staticmethod
    def _draft_head_tp(rank_info: RankInfo, layer_group: AttentionLayerGroup) -> tuple[int, int]:
        """Require one owner for each draft head within the request group."""
        if rank_info.head_tp is None:
            raise ValueError("Standalone draft transfer requires the head TP size and rank")
        size = rank_info.tp_size_per_dp_group * rank_info.cp_size
        rank = (
            rank_info.tp_rank % rank_info.tp_size_per_dp_group
        ) * rank_info.cp_size + rank_info.cp_rank
        if (
            rank_info.head_tp != (size, rank)
            or size * layer_group.kv_head_num_per_rank != layer_group.total_kv_head_num
        ):
            raise ValueError(
                "Every draft KV head must have exactly one owner per request. "
                f"Expected head group {(size, rank)}, got {rank_info.head_tp}."
            )
        return rank_info.head_tp

    def validate_view_head_range(
        self,
        peer_ri: RankInfo,
        local: AttentionLayerGroup,
        peer: AttentionLayerGroup,
        self_pv: PoolView,
        peer_pv: PoolView,
    ) -> None:
        """Check the same head range that the HND or NHD mapper will copy."""
        heads, peer_heads = self._head_counts(peer_ri, self_pv, peer_pv)
        if is_standalone_draft_group(local):
            size, rank = self._draft_head_tp(self._ri, local)
            peer_size, peer_rank = self._draft_head_tp(peer_ri, peer)
            if max(size, peer_size) % min(size, peer_size):
                raise ValueError("Draft head group sizes must divide one another")
            if (heads, peer_heads) != (local.kv_head_num_per_rank, peer.kv_head_num_per_rank):
                raise ValueError("Draft view head counts must match their layer groups")
        elif self._ri.attention.is_mla:
            return
        else:
            size, rank = self._ri.tp_size_per_dp_group, self._ri.tp_rank
            peer_size, peer_rank = peer_ri.tp_size_per_dp_group, peer_ri.tp_rank
        if heads != peer_heads:
            HNDHeadMismatchMapper.head_range_indices(
                size, peer_size, rank, peer_rank, heads, peer_heads
            )

    @staticmethod
    def _draft_group_rank_info(rank_info: RankInfo, layer_group: AttentionLayerGroup) -> RankInfo:
        """Map a draft group using the head placement advertised by its manager."""
        tp_size, tp_rank = AttentionPolicy._draft_head_tp(rank_info, layer_group)
        return replace(
            rank_info,
            tp_size=tp_size,
            tp_rank=tp_rank,
            cp_size=1,
            cp_rank=0,
            dp_size=1,
            dp_rank=0,
            head_tp=None,
            attention=replace(
                rank_info.attention,
                kv_heads_per_rank=layer_group.kv_head_num_per_rank,
                is_mla=False,
                enable_attention_dp=False,
            ),
        )

    def check_peer_compatible(self, peer_ri: RankInfo) -> bool:
        a = self._ri.attention
        b = peer_ri.attention

        return not (
            self._mismatch("is_mla", a.is_mla, b.is_mla)
            or self._fail_if(
                self._ri.cp_size != 1 and peer_ri.cp_size != 1,
                "cp_size must be 1 on at least one side (helix pairs a cp=1 "
                "context instance with a cp=N generation instance)",
                local=self._ri.cp_size,
                peer=peer_ri.cp_size,
            )
            or self._fail_if(
                (self._ri.cp_size != 1 or peer_ri.cp_size != 1)
                and a.tokens_per_block != b.tokens_per_block,
                "helix block-interleaved transfer requires equal "
                "tokens_per_block on both sides (block boundaries must "
                "coincide for [cp_rank::cp_size] ownership)",
                local=a.tokens_per_block,
                peer=b.tokens_per_block,
            )
            or self._mismatch("element_bytes", a.element_bytes, b.element_bytes)
            or self._fail_if(
                not self.head_match(peer_ri)[0]
                and not float(a.tokens_per_block * a.dims_per_head * a.element_bytes).is_integer(),
                "sub-byte head slicing is not byte-aligned",
                tokens_per_block=a.tokens_per_block,
                dims_per_head=a.dims_per_head,
                element_bytes=a.element_bytes,
            )
            or self._tpb_check(a.tokens_per_block, b.tokens_per_block, peer_ri)
            or self._mismatch("dims_per_head", a.dims_per_head, b.dims_per_head)
            or self._fail_if(
                a.is_mla and (a.kv_heads_per_rank != 1 or b.kv_heads_per_rank != 1),
                "MLA requires kv_heads_per_rank == 1 for both ranks",
                local=a.kv_heads_per_rank,
                peer=b.kv_heads_per_rank,
            )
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

    def _head_counts(
        self,
        peer_ri: RankInfo,
        self_pv: Optional[PoolView],
        peer_pv: Optional[PoolView],
    ) -> tuple[int, int]:
        if self_pv is None and peer_pv is None:
            # Topology checks without a view pair use whole-rank metadata.
            return self._ri.attention.kv_heads_per_rank, peer_ri.attention.kv_heads_per_rank
        if self_pv is None or peer_pv is None:
            raise ValueError("Both pool views are required for per-view head geometry")
        return self.view_kv_heads(self_pv), self.view_kv_heads(peer_pv)

    def _head_factors(
        self,
        peer_ri: RankInfo,
        self_pv: Optional[PoolView] = None,
        peer_pv: Optional[PoolView] = None,
    ) -> tuple[int, int]:
        self_tp = self._tp_per_dp(self._ri)
        peer_tp = self._tp_per_dp(peer_ri)
        self_heads, peer_heads = self._head_counts(peer_ri, self_pv, peer_pv)
        return self_heads * self_tp, peer_heads * peer_tp

    def head_match(
        self,
        peer_ri: RankInfo,
        self_pv: Optional[PoolView] = None,
        peer_pv: Optional[PoolView] = None,
    ) -> tuple[bool, bool]:
        """Whether the matched views hold the same heads per rank.

        Without a view pair this compares the rank-wide head counts.
        """
        factor_self, factor_peer = self._head_factors(peer_ri, self_pv, peer_pv)
        is_dup_head = factor_self != factor_peer
        # An MLA target can also own head-sharded GQA draft views.
        self_heads, peer_heads = self._head_counts(peer_ri, self_pv, peer_pv)
        return self_heads == peer_heads, is_dup_head

    def duplicate_head_factors(
        self,
        peer_ri: RankInfo,
        self_pv: Optional[PoolView] = None,
        peer_pv: Optional[PoolView] = None,
    ) -> tuple[int, int]:
        # Head duplication only applies to attention KV.  In particular, do
        # not divide 0 / 0 for an attention-free hybrid PP stage; MambaPolicy
        # computes its TP mapping separately.
        self_heads, peer_heads = self._head_counts(peer_ri, self_pv, peer_pv)
        if self_heads == 0 or peer_heads == 0:
            return 1, 1
        factor_self, factor_peer = self._head_factors(peer_ri, self_pv, peer_pv)
        dup_head = max(1, factor_self // factor_peer)
        peer_dup_head = max(1, factor_peer // factor_self)
        return dup_head, peer_dup_head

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
    ) -> RegionMapperBase:
        """Pick the mapper for one view pair.

        Every view is entries-driven: layer selection always uses explicit
        slot-relative per-layer byte offsets, never positional arithmetic
        (other role classes may interleave between this class's layers).
        The kind only decides the two irreducible semantic differences:

        - REPLICATED skips head matching entirely (bytes are identical on
          every TP rank; fan-in ownership is decided by ``should_send``).
        - Under head mismatch, HND (INDEXED) slices one contiguous head
          range per K/V buffer, while NHD must slice inside every token.

        Head-matched views of any kind collapse into IntactMapper,
        whose run merging degrades to a single whole-region copy per block
        when the selected layers are contiguous on both sides.
        """
        if is_standalone_draft_group(self_lg) and is_standalone_draft_group(peer_lg):
            return AttentionPolicy(
                AttentionPolicy._draft_group_rank_info(self._ri, self_lg)
            ).build_mapper(
                peer_ri=AttentionPolicy._draft_group_rank_info(peer_ri, peer_lg),
                mapper_kind=mapper_kind,
                self_layer_offsets=self_layer_offsets,
                peer_layer_offsets=peer_layer_offsets,
                self_bytes_per_layer=self_bytes_per_layer,
                peer_bytes_per_layer=peer_bytes_per_layer,
                self_buffers_per_layer=self_buffers_per_layer,
                peer_buffers_per_layer=peer_buffers_per_layer,
                self_pv=self_pv,
                peer_pv=peer_pv,
            )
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
        head_match, _ = self.head_match(peer_ri, self_pv, peer_pv)
        if head_match:
            return IntactMapper(
                self_layer_offsets,
                peer_layer_offsets,
                self_bytes_per_layer,
                peer_bytes_per_layer,
                mapper_name=mapper_kind.name,
            )

        if mapper_kind == MapperKind.NHD:
            return NHDHeadMismatchMapper(
                src_layer_offsets=self_layer_offsets,
                dst_layer_offsets=peer_layer_offsets,
                self_ri=self._ri,
                peer_ri=peer_ri,
                self_bytes_per_layer=self_bytes_per_layer,
                peer_bytes_per_layer=peer_bytes_per_layer,
                self_buffers_per_layer=self_buffers_per_layer,
                peer_buffers_per_layer=peer_buffers_per_layer,
                self_kv_heads=self.view_kv_heads(self_pv),
                peer_kv_heads=self.view_kv_heads(peer_pv),
            )

        return HNDHeadMismatchMapper(
            src_layer_offsets=self_layer_offsets,
            dst_layer_offsets=peer_layer_offsets,
            self_ri=self._ri,
            peer_ri=peer_ri,
            self_bytes_per_layer=self_bytes_per_layer,
            peer_bytes_per_layer=peer_bytes_per_layer,
            self_buffers_per_layer=self_buffers_per_layer,
            peer_buffers_per_layer=peer_buffers_per_layer,
            self_kv_heads=self.view_kv_heads(self_pv),
            peer_kv_heads=self.view_kv_heads(peer_pv),
        )

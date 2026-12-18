# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""WeightBuffer: Composite VA layout with zero-copy local + page-pool-backed remote double buffer.

The WeightBuffer is the central component of DWDP weight management. It creates
a composite virtual address space that seamlessly combines:
    - Local region: Zero-copy mapping of the MNNVL handle (no D2D copy)
    - Remote regions (pre/post): Page pool backed buffers for P2P copy targets

Key invariant: The local expert region is NEVER the target of a memcpy. It is
always a direct cuMemMap to the MNNVL physical handle.

NOT a singleton - one instance per DWDP group. However, within a DWDP group
there is exactly one WeightBuffer managing all MoE layers for that group.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

# Try to use tensorrt_llm logger if available, otherwise use standard logging
try:
    from tensorrt_llm.logger import logger
except ImportError:
    logger = logging.getLogger(__name__)

from .page_pool import PagePool, assign_buffer_slots, compute_slot_sizes
from .specs import EdgeInfo, LayerWeightSpecs, MnnvlHandleSet, PageAlignedLayout, lookup_owner
from .split_plan import owner_runs, plan_units
from .vmm import (
    free_va,
    get_allocation_granularity,
    map_handle,
    reserve_va,
    set_access,
    tensor_from_ptr,
    unmap_va,
)


@dataclass
class LayerBufferState:
    """Internal state for a single layer's composite buffer.

    Attributes:
        layer_idx: Layer index.
        va_base: Base virtual address for the first weight's composite buffer
                 (kept for legacy compatibility; may be 0 if unused).
        va_size: Total size of the first weight's reserved VA region.
        layouts: Per-weight PageAlignedLayout.
        tensors: Per-weight full tensor views.
        remote_slices: Per-weight remote slice info.
        mappings: List of (va, size) for all sub-region mappings (for unmap cleanup).
        va_regions: List of (va_base, va_size) for all per-weight VA regions
                    (for free_va cleanup, one entry per weight name).
    """

    layer_idx: int
    va_base: int
    va_size: int
    layouts: Dict[str, PageAlignedLayout]
    tensors: Dict[str, torch.Tensor]
    remote_slices: Dict[str, List[Tuple[torch.Tensor, int, int]]]
    mappings: List[Tuple[int, int]]
    va_regions: List[Tuple[int, int]]


class WeightBuffer:
    """Composite VA layout with zero-copy local + page-pool-backed remote double buffer.

    The WeightBuffer does NOT copy any data. It only sets up VA mappings:
        - Local region: cuMemMap to MNNVL handle (zero-copy, no D2D)
        - Remote region: cuMemMap to page pool (P2P copy target, written by WeightManager)

    Attributes:
        local_start: First local expert index (inclusive).
        local_end: Last local expert index (exclusive).
        dwdp_size: Number of DWDP ranks.
        device_id: CUDA device ordinal.
        granularity: VMM page granularity in bytes.
    """

    __slots__ = (
        "_layer_weight_specs",
        "_handles",
        "_local_start",
        "_local_end",
        "_dwdp_size",
        "_device_id",
        "_granularity",
        "_pool_page_size",
        "_page_pool",
        "_layer_states",
        "_moe_layer_indices",
        "_buffer_slots",
        "_released",
        "_split",
    )

    def __init__(
        self,
        layer_weight_specs: LayerWeightSpecs,
        handles: MnnvlHandleSet,
        local_start: int,
        local_end: int,
        dwdp_size: int,
        device_id: int,
        granularity: Optional[int] = None,
        pool_page_size: Optional[int] = None,
    ):
        """Internal constructor. Use WeightBuffer.create() factory method.

        Args:
            layer_weight_specs: Per-layer weight specifications.
            handles: MNNVL handles from Transport.
            local_start: First local expert index (inclusive).
            local_end: Last local expert index (exclusive).
            dwdp_size: Number of DWDP ranks.
            device_id: CUDA device ordinal.
            granularity: VMM page granularity. If None, queries device.
            pool_page_size: Pool page handle size in bytes. If None,
                defaults to ``PagePool.DEFAULT_PAGE_SIZE_MULTIPLIER *
                granularity`` (16MB on GB200). Must be a multiple of
                granularity.
        """
        self._layer_weight_specs = layer_weight_specs
        self._handles = handles
        self._local_start = local_start
        self._local_end = local_end
        self._dwdp_size = dwdp_size
        self._device_id = device_id

        if granularity is None:
            self._granularity = get_allocation_granularity(device_id)
        else:
            self._granularity = granularity

        if pool_page_size is None:
            self._pool_page_size = PagePool.DEFAULT_PAGE_SIZE_MULTIPLIER * self._granularity
        else:
            self._pool_page_size = pool_page_size

        self._page_pool: Optional[PagePool] = None
        self._layer_states: Dict[int, LayerBufferState] = {}
        self._moe_layer_indices: List[int] = sorted(layer_weight_specs.keys())
        self._released = False
        # RING-SPLIT plan (``split_plan.plan_units`` + per-part views), or None: today's ring.
        self._split: Optional[dict] = None

    @classmethod
    def create(
        cls,
        layer_weight_specs: LayerWeightSpecs,
        handles: MnnvlHandleSet,
        local_start: int,
        local_end: int,
        dwdp_size: int,
        device_id: int,
        num_slots: int = 2,
        peer_ranges=None,
        split_layers=None,
    ) -> WeightBuffer:
        """Create all VA mappings and remote page pool.

        Steps:
            1. Compute page-aligned layout for each (layer, weight) pair
               (num_experts comes from WeightSpec.num_experts per layer)
            2. Allocate page pool for remote double buffer
            3. Create per-layer composite VA mappings
            4. Create tensor views

        Args:
            layer_weight_specs: Per-layer weight specifications
                (includes num_experts per layer).
            handles: MNNVL handles from Transport (local expert data lives here).
            local_start: First local expert index (inclusive).
            local_end: Last local expert index (exclusive).
            dwdp_size: Number of DWDP ranks.
            device_id: CUDA device ordinal.
            num_slots: Ring slots of the remote buffer (``DwdpConfig.num_prefetch_slots``).
            peer_ranges: Per-peer expert ranges (RING-SPLIT only: the owners of a large layer's parts).
            split_layers: RING-SPLIT (TRTLLM_DWDP_SPLIT_LARGE=1): layers whose MoE can run in expert windows; when
                every layer larger than the common size is among them, those layers are pulled in slot-sized parts
                through the ordinary ring slots instead of mapping all slots. None: today's ring.

        Returns:
            Ready-to-use WeightBuffer with all VA mappings established.

        Raises:
            ValueError: If parameters are inconsistent.
        """
        # Validate inputs
        cls._validate_inputs(layer_weight_specs, handles, local_start, local_end, dwdp_size)

        # Create instance
        buffer = cls(
            layer_weight_specs=layer_weight_specs,
            handles=handles,
            local_start=local_start,
            local_end=local_end,
            dwdp_size=dwdp_size,
            device_id=device_id,
        )

        try:
            # Step 1: Compute layouts (uses pool_page_size as pool_granularity
            # so that pre/post sizes are aligned to the pool page boundary).
            layouts = buffer._compute_all_layouts()

            # Step 2: Compute slot sizes and create page pool.
            # Because layouts already have pre/post sizes aligned to
            # pool_page_size, the slot sizes are automatically aligned too.
            buffer._buffer_slots = assign_buffer_slots(layouts, num_slots)
            slot_sizes = compute_slot_sizes(layouts, buffer._buffer_slots)
            split = None
            if split_layers is not None and len(slot_sizes) > num_slots:
                split = buffer._plan_split(layouts, num_slots, peer_ranges, set(split_layers))
            if split is not None:
                buffer._split = split
                buffer._buffer_slots = {
                    layer: split["slots"][split["first_unit"][layer]]
                    for layer in buffer._moe_layer_indices
                }
                slot_sizes = list(split["slot_bytes"])
            elif len(slot_sizes) > num_slots:  # larger layers map the pages of all ring slots
                larger = slot_sizes.pop()
                slot_sizes = [max(size, -(-larger // num_slots)) for size in slot_sizes]

            buffer._page_pool = PagePool.create(
                slot_sizes, device_id, page_size=buffer._pool_page_size
            )

            # Step 3 & 4: Create composite VA mappings and tensor views
            for layer_idx in buffer._moe_layer_indices:
                if split is not None and layer_idx in split["parts"]:
                    buffer._setup_split_layer(layer_idx, layouts[layer_idx])
                else:
                    buffer._setup_layer(layer_idx, layouts[layer_idx])

            logger.info(
                f"[WeightBuffer] Created for {len(buffer._moe_layer_indices)} layers, "
                f"local experts [{local_start}, {local_end}), DWDP size {dwdp_size}"
            )
            gib = 1 << 30
            if split is not None:
                part_gib = [
                    [
                        round(b / gib, 2)
                        for b, (lyr, p) in zip(split["unit_bytes"], split["units"])
                        if lyr == x
                    ]
                    for x in sorted(split["parts"])
                ]
                logger.info(
                    f"[WeightBuffer] RING-SPLIT ({'front' if split.get('front') else 'balanced'}): layers "
                    f"{sorted(split['parts'])} pulled in "
                    f"{[len(split['parts'][x]) for x in sorted(split['parts'])]} parts "
                    f"of "
                    f"{part_gib} GiB "
                    f"(largest "
                    f"{max(b for b, (_, p) in zip(split['unit_bytes'], split['units']) if p is not None) / gib:.2f}"
                    " GiB), "
                    f"{len(split['units'])} units per pass over {num_slots} slots; "
                    f"ring {sum(slot_sizes) / gib:.2f} GiB (slots {[round(x / gib, 2) for x in slot_sizes]})"
                )
            else:
                logger.info(
                    f"[WeightBuffer] ring {sum(slot_sizes) / gib:.2f} GiB "
                    f"(slots {[round(x / gib, 2) for x in slot_sizes]})"
                )

            return buffer

        except Exception:
            buffer.release()
            raise

    @staticmethod
    def _validate_inputs(
        layer_weight_specs: LayerWeightSpecs,
        handles: MnnvlHandleSet,
        local_start: int,
        local_end: int,
        dwdp_size: int,
    ) -> None:
        """Validate constructor inputs."""
        if local_start < 0:
            raise ValueError(f"local_start must be non-negative, got {local_start}")
        if local_end <= local_start:
            raise ValueError(
                f"local_end must be greater than local_start, got {local_end} <= {local_start}"
            )
        if dwdp_size <= 0:
            raise ValueError(f"dwdp_size must be positive, got {dwdp_size}")

        # Verify that every (layer_idx, name) in specs has a matching handle
        for layer_idx, weight_specs in layer_weight_specs.items():
            for name in weight_specs.keys():
                key = (layer_idx, name)
                if key not in handles.handles:
                    raise ValueError(f"Missing handle for {key}")

    def _compute_all_layouts(self) -> Dict[int, Dict[str, PageAlignedLayout]]:
        """Compute page-aligned layouts for all (layer, weight) pairs.

        Uses ``_pool_page_size`` as the ``pool_granularity`` so that pre/post
        region sizes are aligned to the pool page boundary.  This ensures
        each pool-backed region is an exact number of pool pages, eliminating
        cuMemMap overlap between pool handles and the MNNVL handle.
        """
        layouts: Dict[int, Dict[str, PageAlignedLayout]] = {}

        for layer_idx, weight_specs in self._layer_weight_specs.items():
            layouts[layer_idx] = {}

            for name, spec in weight_specs.items():
                handle_size = self._handles.get_size(layer_idx, name)

                layout = PageAlignedLayout.compute(
                    expert_bytes=spec.expert_bytes,
                    num_experts=spec.num_experts,
                    local_start=self._local_start,
                    local_end=self._local_end,
                    granularity=self._granularity,
                    handle_phys_size=handle_size,
                    pool_granularity=self._pool_page_size,
                )
                layouts[layer_idx][name] = layout

        return layouts

    def _setup_layer(
        self,
        layer_idx: int,
        weight_layouts: Dict[str, PageAlignedLayout],
    ) -> None:
        """Set up composite VA tensor views for a single layer.

        Composite VA layout per weight:

            [ pre_region | mnnvl_region | post_region ]
              (page pool)  (MNNVL handle)  (page pool)

        - pre_region  : page-pool fabric pages for remote experts [0, local_start)
        - mnnvl_region: zero-copy mapping of the MNNVL fabric handle
                        (contains local experts [local_start, local_end))
        - post_region : page-pool fabric pages for remote experts [local_end, N)

        Routing table budget (GB200):
            ~928 total entries
            - 696 used by Transport (3 peers × 4 weights × 58 layers, persistent)
            - 232 used here (1 entry per weight per layer, persistent for lifetime)
            = exactly 928 = 0 remaining.

        We achieve 1 routing entry per weight by calling set_access ONCE on the
        full composite VA (va_base, total_size).  Calling it three times
        (once per sub-region) would consume 696 entries here, exhausting the table.
        """
        weight_specs = self._layer_weight_specs[layer_idx]
        buf_slot = self.buffer_index_for_layer(layer_idx)

        layer_state = LayerBufferState(
            layer_idx=layer_idx,
            va_base=0,
            va_size=0,
            layouts=weight_layouts,
            tensors={},
            remote_slices={},
            mappings=[],
            va_regions=[],
        )

        # Track page pool offsets within the slot — each weight name allocates
        # its own pages sequentially within the slot.
        page_pool_offset = 0

        for name, layout in weight_layouts.items():
            spec = weight_specs[name]
            handle = self._handles.get_handle(layer_idx, name)

            # Reserve one contiguous VA for this weight's full composite buffer.
            va_base = reserve_va(layout.total_size, self._granularity)
            all_mappings: List[Tuple[int, int]] = []

            try:
                # --- Map pre-region (page pool pages for remote experts before local) ---
                if layout.pre_size > 0:
                    pre_mappings = self._page_pool.map_pages(
                        slot=buf_slot,
                        va_start=va_base,
                        size=layout.pre_size,
                        page_offset=page_pool_offset,
                    )
                    all_mappings.extend(pre_mappings)
                    page_pool_offset += layout.pre_pages

                # --- Map MNNVL region (zero-copy local expert data) ---
                mnnvl_va = va_base + layout.pre_size
                map_handle(mnnvl_va, layout.mnnvl_size, handle, offset=0)
                all_mappings.append((mnnvl_va, layout.mnnvl_size))

                # --- Map post-region (page pool pages for remote experts after local) ---
                if layout.post_size > 0:
                    post_va = mnnvl_va + layout.mnnvl_size
                    post_mappings = self._page_pool.map_pages(
                        slot=buf_slot,
                        va_start=post_va,
                        size=layout.post_size,
                        page_offset=page_pool_offset,
                    )
                    all_mappings.extend(post_mappings)
                    page_pool_offset += layout.post_pages

                # --- Single set_access for the ENTIRE composite VA ---
                # One cuMemSetAccess call = 1 routing table entry consumed.
                # This is critical: calling it per sub-region would consume 3
                # entries per weight per layer (696 total) and exhaust the
                # routing table on top of Transport's 696 persistent entries.
                set_access(va_base, layout.total_size, self._device_id)

                # --- Create full [num_experts, ...] tensor view ---
                # The VA layout is:
                #   va_base                            -> start of pre-region (pool)
                #   va_base + pre_size                 -> start of mnnvl (local data)
                #   va_base + pre_size + mnnvl_size    -> start of post-region (pool)
                #
                # When pool_granularity > granularity, pre_size may be larger
                # than page_start due to rounding.  The difference is
                # pre_padding bytes of unused pool-backed space at the end of
                # the pre-region.  The tensor view must start at
                # va_base + pre_padding so that expert index 0 maps to the
                # correct physical memory:
                #   expert[0]           @ va_base + pre_padding
                #   expert[local_start] @ va_base + pre_size + data_offset
                #                       = va_base + pre_padding + page_start + data_offset
                #                       = va_base + pre_padding + local_start_bytes
                tensor_start = va_base + layout.pre_padding
                full_tensor = tensor_from_ptr(
                    ptr=tensor_start,
                    shape=spec.full_shape,
                    dtype=spec.dtype,
                    device_id=self._device_id,
                )

            except Exception:
                # Best-effort cleanup on error
                for va, size in all_mappings:
                    try:
                        unmap_va(va, size)
                    except Exception:
                        pass
                try:
                    free_va(va_base, layout.total_size)
                except Exception:
                    pass
                raise

            # Accumulate into layer_state for release() cleanup:
            # - mappings: all (va, size) sub-region mappings (for unmap_va)
            # - va_regions: all (va_base, total_size) per-weight VA (for free_va)
            layer_state.mappings.extend(all_mappings)
            layer_state.va_regions.append((va_base, layout.total_size))

            # Store the full tensor and compute remote slices.
            layer_state.tensors[name] = full_tensor
            remote_slices = self._compute_remote_slices(full_tensor, layout, spec.num_experts)
            layer_state.remote_slices[name] = remote_slices

        self._layer_states[layer_idx] = layer_state

    # --- RING-SPLIT (TRTLLM_DWDP_SPLIT_LARGE=1) ---

    def _plan_split(self, layouts, num_slots: int, peer_ranges, split_layers) -> Optional[dict]:
        """The split plan, or None (today's ring) when a large layer cannot be split. A large layer can be split
        when its MoE runs in expert windows (``split_layers``) and every weight's experts are whole pool pages with
        no pool padding or MNNVL edge, so an expert range maps a contiguous run of slot pages."""
        page = self._pool_page_size
        remote = {i: sum(x.pre_size + x.post_size for x in w.values()) for i, w in layouts.items()}
        common = min(remote.values())
        regular = {i: b for i, b in remote.items() if b == common}
        large = {}
        why = None
        for layer in self._moe_layer_indices:
            if layer in regular:
                continue
            ws = layouts[layer]
            if layer not in split_layers:
                why = f"layer {layer}'s MoE cannot run in expert windows"
            elif peer_ranges is None:
                why = "no peer ranges"
            elif any(
                x.expert_bytes % page
                or x.pre_padding
                or x.data_offset
                or x.trailing_edge
                or x.post_size != (x.num_experts - x.local_end) * x.expert_bytes
                for x in ws.values()
            ):
                why = f"layer {layer}'s experts are not whole {page >> 20} MiB pool pages"
            if why is not None:
                logger.warning(f"[WeightBuffer] RING-SPLIT off: {why}; today's ring")
                return None
            num_experts = next(iter(ws.values())).num_experts
            rem = [e for e in range(num_experts) if not self._local_start <= e < self._local_end]
            runs = owner_runs(rem, lambda e: lookup_owner(e, peer_ranges))
            large[layer] = (runs, [x.expert_bytes for x in ws.values()])
        from .split_moe import split_front

        plan = plan_units(self._moe_layer_indices, regular, large, num_slots, front=split_front())
        if plan is None:
            logger.warning(
                "[WeightBuffer] RING-SPLIT off: a large layer has no part count that fits a slot"
            )
            return None
        plan["first_unit"] = {}
        for u, (layer, _) in enumerate(plan["units"]):
            plan["first_unit"].setdefault(layer, u)
        plan["views"] = {}  # layer -> [ {weight: [n_p, ...] tensor} per part ]
        plan["luts"] = {}  # layer -> [ expert id -> position in part (n_p elsewhere) per part ]
        return plan

    def _setup_split_layer(
        self, layer_idx: int, weight_layouts: Dict[str, PageAlignedLayout]
    ) -> None:
        """A split layer: the composite VA as ``_setup_layer`` (MNNVL region for the local experts), its remote
        experts mapped onto the pages of their part's slot, plus one contiguous view per (part, weight) aliasing the
        same pages (the pull destination and the windowed call's weights). No memory beyond the ring slots."""
        split = self._split
        parts = split["parts"][layer_idx]
        first = split["first_unit"][layer_idx]
        weight_specs = self._layer_weight_specs[layer_idx]
        page = self._pool_page_size
        layer_state = LayerBufferState(
            layer_idx=layer_idx,
            va_base=0,
            va_size=0,
            layouts=weight_layouts,
            tensors={},
            remote_slices={},
            mappings=[],
            va_regions=[],
        )
        # Page offset of (part, weight) inside the part's slot: the weights one after another.
        offsets = []
        for part in parts:
            off, per_w = 0, {}
            for name, layout in weight_layouts.items():
                per_w[name] = off
                off += sum(b - a for _, a, b in part) * layout.expert_bytes // page
            offsets.append(per_w)
        try:
            for name, layout in weight_layouts.items():
                spec = weight_specs[name]
                handle = self._handles.get_handle(layer_idx, name)
                va_base = reserve_va(layout.total_size, self._granularity)
                layer_state.va_regions.append((va_base, layout.total_size))
                mnnvl_va = va_base + layout.pre_size
                map_handle(mnnvl_va, layout.mnnvl_size, handle, offset=0)
                layer_state.mappings.append((mnnvl_va, layout.mnnvl_size))
                for p, part in enumerate(parts):
                    slot = split["slots"][first + p]
                    pos = offsets[p][name]
                    for _, a, b in part:
                        size = (b - a) * layout.expert_bytes
                        layer_state.mappings.extend(
                            self._page_pool.map_pages(
                                slot=slot,
                                va_start=va_base + a * layout.expert_bytes,
                                size=size,
                                page_offset=pos,
                            )
                        )
                        pos += size // page
                set_access(va_base, layout.total_size, self._device_id)
                full_tensor = tensor_from_ptr(
                    ptr=va_base, shape=spec.full_shape, dtype=spec.dtype, device_id=self._device_id
                )
                layer_state.tensors[name] = full_tensor
                layer_state.remote_slices[name] = self._compute_remote_slices(
                    full_tensor, layout, spec.num_experts
                )
            views, luts = [], []
            for p, part in enumerate(parts):
                slot = split["slots"][first + p]
                n_p = sum(b - a for _, a, b in part)
                per_w = {}
                for name, layout in weight_layouts.items():
                    spec = weight_specs[name]
                    size = n_p * layout.expert_bytes
                    va = reserve_va(size, self._granularity)
                    layer_state.va_regions.append((va, size))
                    layer_state.mappings.extend(
                        self._page_pool.map_pages(
                            slot=slot, va_start=va, size=size, page_offset=offsets[p][name]
                        )
                    )
                    set_access(va, size, self._device_id)
                    per_w[name] = tensor_from_ptr(
                        ptr=va,
                        shape=(n_p,) + tuple(spec.full_shape[1:]),
                        dtype=spec.dtype,
                        device_id=self._device_id,
                    )
                views.append(per_w)
                num_experts = next(iter(weight_specs.values())).num_experts
                lut = torch.full((num_experts,), n_p, dtype=torch.int32)
                i = 0
                for _, a, b in part:
                    lut[a:b] = torch.arange(i, i + b - a, dtype=torch.int32)
                    i += b - a
                luts.append(lut.to(f"cuda:{self._device_id}"))
            split["views"][layer_idx] = views
            split["luts"][layer_idx] = luts
        except Exception:
            for va, size in layer_state.mappings:
                try:
                    unmap_va(va, size)
                except Exception:
                    pass
            for va, size in layer_state.va_regions:
                try:
                    free_va(va, size)
                except Exception:
                    pass
            raise
        self._layer_states[layer_idx] = layer_state

    def split_units(self) -> Optional[List[Tuple[int, Optional[int]]]]:
        """RING-SPLIT: the pass's units ``(layer, part or None)`` in order, or None (today's ring)."""
        return None if self._split is None else list(self._split["units"])

    def unit_slot(self, unit: int) -> int:
        return self._split["slots"][unit]

    def split_parts(self, layer_idx: int) -> List[List[Tuple[int, int, int]]]:
        """The pieces ``(owner, first expert, end expert)`` of each part of a split layer."""
        return self._split["parts"][layer_idx]

    def part_view(self, layer_idx: int, part: int, name: str) -> torch.Tensor:
        """``[n_p, ...]`` view of a part's experts (piece order) for weight ``name``."""
        return self._split["views"][layer_idx][part][name]

    def part_lut(self, layer_idx: int, part: int) -> torch.Tensor:
        """``[num_experts]`` int32 on the device: expert id -> its position in the part, ``n_p`` elsewhere."""
        return self._split["luts"][layer_idx][part]

    def local_window_position(self, layer_idx: int) -> int:
        """Where the local-expert window runs among a split layer's parts: after the parts the ring can pull before
        the layer starts (front plan), so it covers the pull of the next one; first in the balanced plan."""
        front = self._split.get("front")
        return 0 if front is None else min(front, len(self._split["parts"][layer_idx]))

    def is_split_layer(self, layer_idx: int) -> bool:
        return self._split is not None and layer_idx in self._split["parts"]

    def _create_tensor_view(
        self,
        va: int,
        shape: Tuple[int, ...],
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Create a tensor view over a VA region."""
        return tensor_from_ptr(va, shape, dtype, self._device_id)

    def _compute_remote_slices(
        self,
        full_tensor: torch.Tensor,
        layout: PageAlignedLayout,
        num_experts: int,
    ) -> List[Tuple[torch.Tensor, int, int]]:
        """Compute remote slices for P2P copy destinations.

        Returns:
            List of (slice_tensor, expert_start, expert_end) for each remote region.
        """
        slices = []

        # Pre-remote region: experts [0, local_start)
        if self._local_start > 0:
            pre_slice = full_tensor[: self._local_start]
            slices.append((pre_slice, 0, self._local_start))

        # Post-remote region: experts [local_end, num_experts)
        if self._local_end < num_experts:
            post_slice = full_tensor[self._local_end :]
            slices.append((post_slice, self._local_end, num_experts))

        return slices

    # --- Tensor access (used by WeightManager at runtime) ---

    def get_full_tensor(self, layer_idx: int, name: str) -> torch.Tensor:
        """Full [num_experts, ...] tensor view over composite VA.

        Local region [local_start:local_end] is zero-copy MNNVL.
        Remote regions are backed by page pool (P2P copy target).

        Args:
            layer_idx: Layer index.
            name: Weight name.

        Returns:
            Full tensor view.

        Raises:
            KeyError: If layer/weight not found.
            RuntimeError: If buffer has been released.
        """
        if self._released:
            raise RuntimeError("WeightBuffer has been released")
        if layer_idx not in self._layer_states:
            raise KeyError(f"Layer {layer_idx} not found")
        if name not in self._layer_states[layer_idx].tensors:
            raise KeyError(f"Weight '{name}' not found in layer {layer_idx}")
        return self._layer_states[layer_idx].tensors[name]

    def get_remote_slices(self, layer_idx: int, name: str) -> List[Tuple[torch.Tensor, int, int]]:
        """Get (slice_tensor, expert_start, expert_end) for each remote region.

        These are P2P copy destinations. WeightManager copies peer data here.

        Args:
            layer_idx: Layer index.
            name: Weight name.

        Returns:
            List of (tensor_slice, start_idx, end_idx) for remote regions.

        Raises:
            KeyError: If layer/weight not found.
            RuntimeError: If buffer has been released.
        """
        if self._released:
            raise RuntimeError("WeightBuffer has been released")
        if layer_idx not in self._layer_states:
            raise KeyError(f"Layer {layer_idx} not found")
        if name not in self._layer_states[layer_idx].remote_slices:
            raise KeyError(f"Weight '{name}' not found in layer {layer_idx}")
        return self._layer_states[layer_idx].remote_slices[name]

    # --- Edge info (used by orchestrator for one-time setup) ---

    def get_edge_info(self, layer_idx: int, name: str) -> EdgeInfo:
        """Page-alignment edge info for setup-time peer data fill.

        Args:
            layer_idx: Layer index.
            name: Weight name.

        Returns:
            EdgeInfo with data_offset, leading_edge, trailing_edge.

        Raises:
            KeyError: If layer/weight not found.
        """
        return self.get_layout(layer_idx, name).get_edge_info()

    def get_data_offset(self, layer_idx: int, name: str) -> int:
        """Byte offset where local data starts within MNNVL handle.

        Args:
            layer_idx: Layer index.
            name: Weight name.

        Returns:
            Data offset in bytes.
        """
        return self.get_layout(layer_idx, name).data_offset

    def compute_peer_data_offset(self, layer_idx: int, name: str, peer_local_start: int) -> int:
        """Compute data_offset for a peer rank given their local_start.

        layer_idx is required because different layers may have
        different expert_bytes, affecting page alignment.

        Args:
            layer_idx: Layer index.
            name: Weight name.
            peer_local_start: The peer rank's local_start expert index.

        Returns:
            Data offset in bytes for the peer.
        """
        layout = self.get_layout(layer_idx, name)
        peer_start_bytes = peer_local_start * layout.expert_bytes
        peer_page_start = (peer_start_bytes // self._granularity) * self._granularity
        return peer_start_bytes - peer_page_start

    # --- Layout queries (diagnostics, tests) ---

    def get_layout(self, layer_idx: int, name: str) -> PageAlignedLayout:
        """Page-aligned layout for a specific (layer, weight) pair.

        Args:
            layer_idx: Layer index.
            name: Weight name.

        Returns:
            PageAlignedLayout for this weight.

        Raises:
            KeyError: If layer/weight not found.
        """
        if layer_idx not in self._layer_states:
            raise KeyError(f"Layer {layer_idx} not found")
        if name not in self._layer_states[layer_idx].layouts:
            raise KeyError(f"Weight '{name}' not found in layer {layer_idx}")
        return self._layer_states[layer_idx].layouts[name]

    @property
    def granularity(self) -> int:
        """CUDA VMM page granularity in bytes (typically 2MB on GB200)."""
        return self._granularity

    @property
    def pool_page_size(self) -> int:
        """Pool page handle size in bytes (typically 16MB on GB200)."""
        return self._pool_page_size

    @property
    def layer_indices(self) -> List[int]:
        """MoE layer indices managed by this buffer."""
        return self._moe_layer_indices.copy()

    @property
    def local_start(self) -> int:
        """First local expert index (inclusive)."""
        return self._local_start

    @property
    def local_end(self) -> int:
        """Last local expert index (exclusive)."""
        return self._local_end

    @property
    def dwdp_size(self) -> int:
        """Number of DWDP ranks."""
        return self._dwdp_size

    @property
    def device_id(self) -> int:
        """CUDA device ordinal."""
        return self._device_id

    @property
    def num_slots(self) -> int:
        """Number of ring slots; a buffer index past them maps the pages of all of them."""
        return self._page_pool.num_slots

    def buffer_index_for_layer(self, layer_idx: int) -> int:
        """Buffer slot of a MoE layer, as assigned by ``assign_buffer_slots``.

        Args:
            layer_idx: Layer index.

        Returns:
            Buffer slot index.
        """
        return self._buffer_slots[layer_idx]

    def weight_names(self, layer_idx: int) -> List[str]:
        """Get weight names for a specific layer.

        Args:
            layer_idx: Layer index.

        Returns:
            List of weight names.
        """
        if layer_idx not in self._layer_weight_specs:
            raise KeyError(f"Layer {layer_idx} not found")
        return list(self._layer_weight_specs[layer_idx].keys())

    # --- Lifecycle ---

    def release(self) -> None:
        """Release all CUDA VMM resources. Idempotent. Safe from __del__."""
        if self._released:
            return

        self._released = True

        # Unmap and free all VA regions
        for layer_idx, state in self._layer_states.items():
            # First unmap all sub-region mappings (must precede free_va)
            for va, size in state.mappings:
                try:
                    unmap_va(va, size)
                except Exception as e:
                    logger.warning(f"[WeightBuffer] Failed to unmap layer {layer_idx}: {e}")

            # Free each per-weight VA region
            for va_base, va_size in state.va_regions:
                try:
                    free_va(va_base, va_size)
                except Exception as e:
                    logger.warning(
                        f"[WeightBuffer] Failed to free VA {va_base:#x} for layer {layer_idx}: {e}"
                    )

            # Legacy fallback: free va_base/va_size if va_regions is empty
            # (handles old-style single-VA LayerBufferState from older code paths)
            if not state.va_regions and state.va_base != 0:
                try:
                    free_va(state.va_base, state.va_size)
                except Exception as e:
                    logger.warning(f"[WeightBuffer] Failed to free VA for layer {layer_idx}: {e}")

        self._layer_states.clear()

        # Release page pool
        if self._page_pool is not None:
            self._page_pool.release()
            self._page_pool = None

        logger.debug("[WeightBuffer] Released all resources")

    def __del__(self):
        """Clean up on destruction."""
        try:
            self.release()
        except Exception:
            pass

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.release()
        return False

    # --- Debug utilities ---

    def debug_info(self) -> Dict:
        """Get debug information about the buffer state.

        Returns:
            Dictionary with debug information.
        """
        info = {
            "local_range": (self._local_start, self._local_end),
            "dwdp_size": self._dwdp_size,
            "device_id": self._device_id,
            "granularity": self._granularity,
            "pool_page_size": self._pool_page_size,
            "num_layers": len(self._moe_layer_indices),
            "layer_indices": self._moe_layer_indices,
            "released": self._released,
        }

        if self._page_pool is not None:
            info["page_pool"] = {
                "page_size": self._page_pool.page_size,
                "slot0_pages": self._page_pool.num_pages(0),
                "slot1_pages": self._page_pool.num_pages(1),
                "slot0_size": self._page_pool.slot_size(0),
                "slot1_size": self._page_pool.slot_size(1),
            }

        return info

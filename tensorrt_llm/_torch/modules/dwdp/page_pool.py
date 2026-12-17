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

"""Page pool for the DWDP remote prefetch slots.

The page pool manages per-page handles for the remote regions of the
composite buffer. One pool per prefetch slot (``DwdpConfig.num_prefetch_slots``,
two by default).

Each pool is a list of page-sized local (``CU_MEM_HANDLE_TYPE_NONE``) handles
that can be mapped at different VA positions for different layers. Pages are
reused across layers in the same slot:
    - Layer 3 (buf_idx=0): pool[0] pages 0..K for pre/post regions
    - Layer 5 (buf_idx=0): SAME pool[0] pages (slot reuse)
    - Layer 4 (buf_idx=1): pool[1] pages 0..M

This naturally handles heterogeneous layers: each layer maps exactly the pages
it needs, even if remote sizes differ across layers.

The pages are never exported: they are mapped next to the fabric handle of a
weight's local experts in one VA reservation, and one set_access covers the
whole reservation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Tuple

from tensorrt_llm.logger import logger

from .vmm import (
    align_up,
    create_local_handle,
    get_allocation_granularity,
    map_handle,
    release_handle,
    unmap_va,
)

if TYPE_CHECKING:
    from .specs import PageAlignedLayout

#: Bytes of page handles whose release raised, over every pool this process
#: has released. Such memory may still be mapped, and the pool that held it
#: is gone, so the count lives here rather than on the pool.
_unreleased_bytes = 0


def unreleased_page_bytes() -> int:
    """Bytes of DWDP page handles that failed to release in this process."""
    return _unreleased_bytes


class PagePool:
    """Pool of per-page local handles for the remote prefetch slots.

    One pool per prefetch slot. Each pool is a list of page-sized
    ``CU_MEM_HANDLE_TYPE_NONE`` handles. Different layers map these pages at
    different VA positions within their composite VA.

    Pages are reused across layers in the same slot:
        - Layer 3 (buf_idx=0): pool[0] pages 0..K for pre/post regions
        - Layer 5 (buf_idx=0): SAME pool[0] pages (slot reuse)
        - Layer 4 (buf_idx=1): pool[1] pages 0..M

    Pool page size vs VMM granularity:
        Each pool handle is ``page_size`` bytes (default 8 * granularity =
        16MB on GB200).  Larger pool pages reduce the number of cuMemMap
        calls and live mappings by 8x.  With 2MB pages, 4 processes on a
        GB200 node run out of memory at ~130K live mappings per process.

    Attributes:
        device_id: CUDA device ordinal.
        granularity: VMM page granularity in bytes (typically 2MB).
        page_size: Pool page handle size in bytes (typically 16MB).
        slot_sizes: Size of each slot in bytes.
        slot_pages: Number of pool pages in each slot.
    """

    __slots__ = (
        "__weakref__",
        "_device_id",
        "_granularity",
        "_page_size",
        "_slot_sizes",
        "_slot_pages",
        "_page_handles",
        "_released",
        "_num_release_failures",
    )

    # Default pool page multiplier: each pool handle = 8 * granularity.
    # On GB200 with 2MB granularity this gives 16MB pool pages, reducing
    # cuMemMap calls by 8x compared to 1 * granularity.
    DEFAULT_PAGE_SIZE_MULTIPLIER = 8

    def __init__(
        self,
        slot_sizes: List[int],
        device_id: int,
        granularity: int | None = None,
        page_size: int | None = None,
    ):
        """Create a page pool with the specified slot sizes.

        Args:
            slot_sizes: Per-slot ``max_remote_bytes``, computed as max over
                all layers assigned to each slot.
            device_id: CUDA device ordinal.
            granularity: VMM page granularity in bytes. If None, queries the
                device.
            page_size: Pool page handle size in bytes. Must be a positive
                multiple of ``granularity``. If None, defaults to
                ``DEFAULT_PAGE_SIZE_MULTIPLIER * granularity`` (16MB on GB200).
        """
        self._device_id = device_id
        self._num_release_failures = 0

        if granularity is None:
            self._granularity = get_allocation_granularity(device_id)
        else:
            self._granularity = granularity

        if page_size is None:
            self._page_size = self.DEFAULT_PAGE_SIZE_MULTIPLIER * self._granularity
        else:
            if page_size <= 0 or page_size % self._granularity != 0:
                raise ValueError(
                    f"page_size must be a positive multiple of granularity "
                    f"({self._granularity}), got {page_size}"
                )
            # page_size must also be a power of 2 because vmm.align_up
            # requires it (used in map_pages for safety alignment).
            if (page_size & (page_size - 1)) != 0:
                raise ValueError(f"page_size must be a power of 2, got {page_size}")
            self._page_size = page_size

        self._slot_sizes = list(slot_sizes)
        # Number of pool pages per slot, using page_size (not granularity).
        self._slot_pages = [
            align_up(size, self._page_size) // self._page_size for size in slot_sizes
        ]

        # Allocate per-page LOCAL handles for each slot.
        # Uses HANDLE_TYPE_NONE (not fabric) — these pages are only accessed
        # locally (P2P writes + local reads).  Non-fabric handles do NOT
        # consume NVLink fabric routing table entries, which are limited to
        # ~928 per GPU on GB200 and must be reserved for MNNVL expert data.
        #
        # Each handle is page_size bytes (e.g. 16MB), NOT granularity bytes.
        # This is the key change that reduces cuMemMap calls by 8x.
        self._page_handles: List[List[int]] = []
        self._released = False

        for slot_idx, num_pages in enumerate(self._slot_pages):
            handles = []
            for page_idx in range(num_pages):
                try:
                    handle = create_local_handle(self._page_size, device_id)
                    handles.append(handle)
                except BaseException as e:
                    # Release every page made so far exactly once, here, as release() does: a
                    # page that fails to release is logged, so the others are still released and
                    # this allocation error stays the one raised; release() also marks the pool
                    # released, so __del__ does not release the handles again once the driver
                    # may have reused their values.
                    self._page_handles.append(handles)
                    self.release()
                    if isinstance(e, Exception):
                        raise RuntimeError(
                            f"Failed to allocate page {page_idx} in slot {slot_idx}: {e}"
                        ) from e
                    raise
            self._page_handles.append(handles)
            logger.debug(
                f"[PagePool] Allocated {num_pages} pages ({self._page_size} B each) "
                f"for slot {slot_idx} ({self._slot_sizes[slot_idx]} bytes)"
            )

        from tensorrt_llm._torch.memory.monitor import providers

        providers.register_component(providers.DwdpPagePoolProvider, self, device_id)

    @classmethod
    def create(
        cls,
        slot_sizes: List[int],
        device_id: int,
        page_size: int | None = None,
        *,
        granularity: int | None = None,
    ) -> PagePool:
        """Factory method to create a page pool.

        Args:
            slot_sizes: Per-slot ``max_remote_bytes``, computed as max over
                all layers assigned to each slot.
            device_id: CUDA device ordinal.
            page_size: Pool page handle size in bytes. If None, uses default
                (8 * granularity = 16MB on GB200).
            granularity: VMM page granularity in bytes. If None, queries the
                device.

        Returns:
            Initialized PagePool instance.
        """
        return cls(slot_sizes, device_id, granularity=granularity, page_size=page_size)

    @property
    def device_id(self) -> int:
        """Get CUDA device ordinal."""
        return self._device_id

    @property
    def granularity(self) -> int:
        """Get VMM page granularity in bytes (typically 2MB)."""
        return self._granularity

    @property
    def page_size(self) -> int:
        """Get pool page handle size in bytes (typically 16MB)."""
        return self._page_size

    @property
    def num_slots(self) -> int:
        """Get number of prefetch slots."""
        return len(self._page_handles)

    def num_pages(self, slot: int) -> int:
        """Get the number of pages a slot is configured to hold.

        This is a configuration value, not a measure of occupancy: it keeps
        its value after :meth:`release` has handed every page back to the
        driver. Use :meth:`held_pages` for what the pool currently holds.

        Args:
            slot: Prefetch slot index.

        Returns:
            Number of pages the slot is configured for; unchanged by :meth:`release`.
        """
        return self._slot_pages[slot]

    def held_pages(self, slot: int) -> int:
        """Pages whose handles the pool currently owns.

        Drops to zero once :meth:`release` runs, which makes this the figure
        to use for physical occupancy. :meth:`num_pages` would still report
        a full pool at that point.

        A handle whose release raised is dropped from this count; its bytes
        are added to :func:`unreleased_page_bytes`, since the memory may still
        be resident.

        Args:
            slot: Prefetch slot index.

        Returns:
            Number of page handles currently held.
        """
        if slot < 0 or slot >= len(self._page_handles):
            raise IndexError(f"Invalid slot {slot}, must be in [0, {len(self._page_handles)})")
        return len(self._page_handles[slot])

    def held_bytes(self) -> int:
        """Total bytes of page handles currently held across all slots.

        Reads a single snapshot of ``_page_handles`` so a concurrent
        :meth:`release` sees a consistent all-or-nothing total.
        """
        page_handles = self._page_handles
        return sum(len(handles) for handles in page_handles) * self._page_size

    def slot_size(self, slot: int) -> int:
        """Get the size of a slot in bytes.

        Args:
            slot: Prefetch slot index.

        Returns:
            Size of the slot in bytes.
        """
        return self._slot_sizes[slot]

    def get_page_handle(self, slot: int, page_idx: int) -> int:
        """Get handle for a specific page.

        Args:
            slot: Prefetch slot index.
            page_idx: Page index within the slot.

        Returns:
            Page handle as integer.

        Raises:
            IndexError: If slot or page_idx is out of range.
            RuntimeError: If pool has been released.
        """
        if self._released:
            raise RuntimeError("PagePool has been released")
        if slot < 0 or slot >= len(self._page_handles):
            raise IndexError(f"Invalid slot {slot}, must be in [0, {len(self._page_handles)})")
        if page_idx < 0 or page_idx >= len(self._page_handles[slot]):
            raise IndexError(
                f"Invalid page_idx {page_idx} for slot {slot}, "
                f"must be in [0, {len(self._page_handles[slot])})"
            )
        return self._page_handles[slot][page_idx]

    def map_pages(
        self,
        slot: int,
        va_start: int,
        size: int,
        page_offset: int = 0,
    ) -> List[Tuple[int, int]]:
        """Map pages from pool[slot] starting at page_offset into VA.

        Maps ceil(size / page_size) pool page handles sequentially:
            cuMemMap(va_start + i*page_size, page_size, 0,
                     pages[slot][page_offset + i], 0)

        Each cuMemMap call maps exactly ``page_size`` bytes (the full pool
        handle). Using 16MB pool pages instead of 2MB VMM pages reduces the
        number of cuMemMap calls by 8x.

        Args:
            slot: Prefetch slot index.
            va_start: Page-aligned VA position to start mapping.
            size: Total bytes to map (must be a multiple of page_size;
                callers should use pool_granularity-aligned pre/post sizes).
            page_offset: First page index within the pool slot.

        Returns:
            List of (va, size) tuples for each mapping made.

        Raises:
            ValueError: If mapping would exceed available pages.
            RuntimeError: If pool has been released.
        """
        if self._released:
            raise RuntimeError("PagePool has been released")

        aligned_size = align_up(size, self._page_size)
        num_pages_needed = aligned_size // self._page_size

        if page_offset + num_pages_needed > len(self._page_handles[slot]):
            raise ValueError(
                f"Mapping {num_pages_needed} pages from offset {page_offset} "
                f"exceeds slot {slot} capacity of {len(self._page_handles[slot])} pages"
            )

        mappings = []
        try:
            for i in range(num_pages_needed):
                va = va_start + i * self._page_size
                handle = self._page_handles[slot][page_offset + i]
                map_handle(va, self._page_size, handle, offset=0)
                mappings.append((va, self._page_size))
        except BaseException:
            try:
                self.unmap_pages(mappings)
            except BaseException as unmap_error:  # noqa: BLE001 - cleanup must never mask the original
                logger.warning(
                    f"[PagePool] Failed to unmap partial pages during rollback: {unmap_error}"
                )
            raise

        # NOTE: set_access is intentionally NOT called here.
        # The caller (WeightBuffer._setup_layer) issues a single
        # cuMemSetAccess for the entire composite VA (pre + mnnvl + post)
        # after all sub-regions are mapped.  This reduces the total number
        # of cuMemSetAccess calls from 3 per weight per layer to 1, which
        # is necessary to stay within the CUDA VMM NVLink fabric routing
        # table limit on GB200 MNNVL nodes.

        return mappings

    def unmap_pages(self, mappings: List[Tuple[int, int]]) -> None:
        """Unmap previously mapped pages.

        Args:
            mappings: List of (va, size) tuples from map_pages().
        """
        for va, size in mappings:
            try:
                unmap_va(va, size)
            except Exception as e:
                logger.warning(f"[PagePool] Failed to unmap VA {va:#x}: {e}")

    def release(self) -> None:
        """Release all page handles. Idempotent. Safe from __del__."""
        if self._released:
            return

        self._released = True

        global _unreleased_bytes
        for slot_idx, handles in enumerate(self._page_handles):
            for page_idx, handle in enumerate(handles):
                try:
                    release_handle(handle)
                except Exception as e:
                    self._num_release_failures += 1
                    _unreleased_bytes += self._page_size
                    logger.warning(
                        f"[PagePool] Failed to release page {page_idx} in slot {slot_idx}: {e}"
                    )

        self._page_handles = [[] for _ in self._slot_pages]
        if self._num_release_failures:
            logger.warning(
                f"[PagePool] {self._num_release_failures} page handle(s) failed to "
                "release; that memory may still be resident"
            )
        logger.debug("[PagePool] Released all page handles")

    def __del__(self):
        """Clean up on destruction (best-effort; errors logged to debug)."""
        try:
            self.release()
        except Exception as e:
            logger.debug(f"[PagePool] __del__ release failed (ignored): {e!r}")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.release()
        return False


def compute_slot_sizes(
    layouts: dict[int, dict[str, "PageAlignedLayout"]],  # noqa: F821
    buffer_slot_assignments: dict[int, int],
    num_slots: int,
) -> List[int]:
    """Compute the required slot sizes for a set of layouts.

    For each slot, computes the maximum remote buffer size across all
    layers assigned to that slot.

    Args:
        layouts: Mapping from layer_idx to {weight_name: PageAlignedLayout}.
        buffer_slot_assignments: Slot of every layer in ``layouts``, in
            ``[0, num_slots)`` (``WeightBuffer.buffer_index_for_layer``).
        num_slots: Number of prefetch slots.

    Returns:
        Per-slot sizes in bytes, ``num_slots`` entries.
    """

    slot_sizes = [0] * num_slots

    for layer_idx, weight_layouts in layouts.items():
        slot = buffer_slot_assignments[layer_idx]

        # Sum remote sizes across all weight names within a layer.
        # Each weight name needs its own pool pages (they hold different data
        # and are prefetched independently by the WeightManager).
        layer_remote_total = 0
        for layout in weight_layouts.values():
            layer_remote_total += layout.pre_size + layout.post_size

        slot_sizes[slot] = max(slot_sizes[slot], layer_remote_total)

    return slot_sizes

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
"""Startup gates for the Mooncake store connector.

Every rejection here is a configuration whose failure mode is a wrong answer
rather than a slow one: KV replayed without all of the state it was computed
with. Beam search, attention data parallelism and Mamba caches are rejected for
all connectors in `py_executor`, so they are not repeated here.

Checks run at construction, before any request is admitted, so a bad deployment
fails at startup instead of after the first cache hit.
"""

import os
from typing import TYPE_CHECKING, Optional

from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from ..kv_cache_layout import KvCacheLayout
    from .config import MooncakeStoreConnectorConfig

__all__ = [
    "validate_donation_budget",
    "validate_layout",
    "validate_llm_args",
    "validate_node_budget",
]

_GIB = 1 << 30

#: Host memory to leave unclaimed after the segments, covering page cache,
#: allocator arenas and the runtime's own host buffers, none of which are
#: accounted for below.
NODE_BUDGET_RESERVE_BYTES = 32 * _GIB


def validate_llm_args(llm_args: TorchLlmArgs) -> None:
    """Reject parallel and model configurations this connector cannot serve."""
    if llm_args.context_parallel_size > 1:
        raise NotImplementedError(
            "The mooncake-store connector does not support context parallelism. "
            "A stored page is keyed by the tokens it holds, but under context "
            "parallelism a rank holds a slice of the sequence rather than whole "
            "blocks of it, so the same key would name different bytes on "
            "different ranks."
        )

    if llm_args.pipeline_parallel_size > 1:
        raise NotImplementedError(
            "The mooncake-store connector does not support pipeline parallelism. "
            "Keys are namespaced per rank, so each stage would store only its own "
            "layers and a prefix hit would require every stage to agree; that path "
            "is untested. Run with tensor parallelism only."
        )

    # Only configs with an index-V cache declare the setting.
    sparse_config = llm_args.sparse_attention_config
    if sparse_config is not None and not getattr(sparse_config, "sparse_disable_index_value", True):
        raise NotImplementedError(
            "The mooncake-store connector requires "
            "sparse_attention_config.sparse_disable_index_value=True. The index-V "
            "cache is a plain tensor outside the KV cache manager's paged pools, "
            "so it is neither described to the connector nor transferred; a "
            "replayed prefix would carry index-K from the store alongside stale "
            "index-V. This is the same restriction disaggregated serving applies."
        )


def _available_host_memory() -> Optional[int]:
    """Host memory the kernel says is available, or `None` if unknowable.

    `MemAvailable` rather than free pages: weights read during startup fill the
    page cache, which a segment allocation reclaims but `SC_AVPHYS_PAGES` does
    not count, understating what is usable by hundreds of gigabytes.
    """
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    # "MemAvailable:   123456 kB"
                    return int(line.split()[1]) * 1024
    except (OSError, IndexError, ValueError):
        pass
    # Kernels before 3.14 and non-Linux hosts do not publish MemAvailable, so
    # fall back to free pages and keep the check conservative.
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES")
    except (ValueError, OSError):
        return None


def validate_node_budget(
    config: "MooncakeStoreConnectorConfig",
    *,
    ranks_on_node: Optional[int] = None,
    available_bytes: Optional[int] = None,
    may_encode_pages: bool = False,
    staging_bytes_per_direction: Optional[int] = None,
    include_segment: bool = True,
) -> None:
    """Reject a segment size this node cannot afford once every rank asks.

    Contribution is per rank but host DRAM is a per-node limit, so eight ranks
    at 160 GiB want 1280 GiB of a node that has around 956 GiB. Unchecked, that
    surfaces as the OOM killer minutes later rather than as a failed
    allocation. A server that lends nothing is still checked: its staging
    buffers are pinned either way.

    Args:
        config: The resolved connector configuration.
        ranks_on_node: Ranks of this server sharing this physical node.
            Defaults to the local MPI communicator's size.
        available_bytes: Host memory to measure against. Defaults to the
            kernel's own figure.
        may_encode_pages: Whether pages may go through the cache's cold-page
            codec, whose arenas are pinned staging of the same ceiling whether
            or not `stage_through_host` is set. Only the cache knows once it is
            built, so a caller that cannot rule it out passes True.
        staging_bytes_per_direction: Override for the pinned staging size per
            active direction per rank. Defaults to ``MAX_STAGING_BUFFER_BYTES``;
            used to re-check oversized encoded arenas whose single-page floor
            exceeds the default ceiling.
        include_segment: Whether the local pool segment is still unallocated and
            should be counted against ``available_bytes``. Pass ``False`` after
            ``_open_store()`` has already mounted the segment so current
            ``MemAvailable`` is not double-charged for it.
    """
    from tensorrt_llm._utils import local_mpi_size

    if ranks_on_node is None:
        try:
            ranks_on_node = max(1, local_mpi_size())
        except Exception:  # noqa: BLE001 - a missing communicator must not block startup
            ranks_on_node = 1

    segment_per_rank = max(0, config.global_segment_size) if include_segment else 0
    segment_claim = ranks_on_node * segment_per_rank
    # Staging is pinned for the process's lifetime and comes out of the same
    # DRAM, so it belongs in the sum even when no segment is mounted.
    staging_claim = 0
    if config.stage_through_host or may_encode_pages:
        from .staging import MAX_STAGING_BUFFER_BYTES

        per_direction = (
            MAX_STAGING_BUFFER_BYTES
            if staging_bytes_per_direction is None
            else int(staging_bytes_per_direction)
        )
        # One pool per direction, and a capacity-only rank opens neither.
        directions = int(config.role.loads) + int(config.role.saves)
        staging_claim = ranks_on_node * directions * per_direction

    claimed = segment_claim + staging_claim
    if claimed <= 0:
        return

    if available_bytes is None:
        available_bytes = _available_host_memory()
    if available_bytes is None:
        logger.warning(
            "mooncake-store: cannot read this node's available memory, so the "
            f"{claimed / _GIB:.1f} GiB the {ranks_on_node} rank(s) here claim "
            "for the pool is not checked against it."
        )
        return

    budget = available_bytes - NODE_BUDGET_RESERVE_BYTES
    if claimed <= budget:
        logger.warning(
            f"mooncake-store: {ranks_on_node} rank(s) on this node will claim "
            f"{claimed / _GIB:.1f} GiB of host memory for the pool, within the "
            f"{budget / _GIB:.1f} GiB available after a "
            f"{NODE_BUDGET_RESERVE_BYTES / _GIB:.0f} GiB reserve."
        )
        return

    affordable = (budget - staging_claim) // ranks_on_node
    if affordable > 0:
        remedy = (
            f"Lower segment_size to at most {affordable / _GIB:.1f} GiB, or run "
            f"fewer ranks per node."
        )
    else:
        remedy = (
            f"Lending nothing would not be enough: the {staging_claim / _GIB:.1f} "
            f"GiB of pinned staging buffers alone overruns the budget. Run fewer "
            f"ranks per node"
            + (
                ", or turn off stage_through_host."
                if config.stage_through_host and not may_encode_pages
                else "."
            )
        )
    if may_encode_pages and staging_claim:
        remedy += (
            " The staging is counted because kv_cache_compression_config is set: its "
            "method may give the cache a cold-page codec, whose pages pass through "
            "pinned arenas whatever stage_through_host says."
        )
    raise ValueError(
        f"mooncake-store: this node cannot afford what the pool is configured "
        f"to claim from it. {ranks_on_node} rank(s) here would lend "
        f"{segment_per_rank / _GIB:.1f} GiB each and pin "
        f"{staging_claim / _GIB:.1f} GiB of staging between them, "
        f"{claimed / _GIB:.1f} GiB in total, but only "
        f"{available_bytes / _GIB:.1f} GiB is available and "
        f"{NODE_BUDGET_RESERVE_BYTES / _GIB:.0f} GiB of that is reserved for "
        f"weights and the runtime's own host buffers. {remedy} "
        f"Contribution is per rank, so a server's demand on its node grows "
        f"with its parallelism."
    )


def _cgroup_room(
    proc_cgroup: str = "/proc/self/cgroup", root: str = "/sys/fs/cgroup"
) -> Optional[int]:
    """Least room left under any cgroup v2 memory limit above this process.

    Room is the limit less what reclaim cannot free: usage less the page
    cache that reclaim can drop, which leaves out shared memory and
    unevictable (mlocked) pages. `None` when no limit applies or one is
    unreadable.
    """
    try:
        with open(proc_cgroup) as handle:
            path = next(
                (line.strip().split("::", 1)[1] for line in handle if line.startswith("0::")), None
            )
    except OSError:
        return None
    if path is None:
        return None
    rooms = []
    parts = [part for part in path.split("/") if part]
    for depth in range(len(parts), -1, -1):
        directory = os.path.join(root, *parts[:depth])
        try:
            with open(os.path.join(directory, "memory.max")) as handle:
                limit = handle.read().strip()
        except OSError:
            continue
        if not limit.isdigit():
            continue
        # A known finite limit always counts, however little else is readable.
        try:
            with open(os.path.join(directory, "memory.current")) as handle:
                current = int(handle.read().strip())
        except (OSError, ValueError):
            rooms.append(0)  # usage unknown: assume no room rather than drop the limit
            continue
        try:
            with open(os.path.join(directory, "memory.stat")) as handle:
                stat = dict(line.split() for line in handle if len(line.split()) == 2)
            reclaimable = max(
                0, int(stat["file"]) - int(stat["shmem"]) - int(stat.get("unevictable", 0))
            )
        except (OSError, KeyError, ValueError):
            reclaimable = 0  # no page-cache allowance without the statistics
        rooms.append(int(limit) - (current - reclaimable))
    return min(rooms) if rooms else None


def validate_donation_budget(
    segment_size: int, local_buffer_size: int, *, available_bytes: Optional[int] = None
) -> None:
    """Reject a donation this node cannot back, before any of it is allocated.

    A donor runs beside the node's servers, so a segment larger than what is
    left surfaces as the OOM killer once Mooncake touches it rather than as a
    failed start. The same measure and reserve as `validate_node_budget`.

    The host's figure is capped by the room under any container (cgroup)
    memory limit.

    Args:
        segment_size: Bytes the donor lends.
        local_buffer_size: Mooncake's per-process transfer buffer, also host memory.
        available_bytes: Host memory to measure against. Defaults to the
            kernel's own figure, capped by the room under any cgroup v2
            memory limit of the job.
    """
    claimed = segment_size + local_buffer_size
    if available_bytes is None:
        available_bytes = _available_host_memory()
        # A container's memory limit can be far below what the host has free.
        room = _cgroup_room()
        if room is not None:
            available_bytes = room if available_bytes is None else min(available_bytes, room)
    if available_bytes is None:
        logger.warning(
            "mooncake-store: cannot read this node's available memory, so the "
            f"{claimed / _GIB:.1f} GiB donation is not checked against it."
        )
        return
    budget = available_bytes - NODE_BUDGET_RESERVE_BYTES
    if claimed <= budget:
        return
    affordable = max(0, budget - local_buffer_size)
    raise ValueError(
        f"mooncake-store: this node cannot back a {segment_size / _GIB:.1f} GiB donation "
        f"(plus a {local_buffer_size / _GIB:.2f} GiB transfer buffer): only "
        f"{available_bytes / _GIB:.1f} GiB is available and "
        f"{NODE_BUDGET_RESERVE_BYTES / _GIB:.0f} GiB of that is reserved for the "
        f"node's servers. Lower --segment_size to at most {affordable / _GIB:.1f} GiB."
    )


def validate_layout(layout: "KvCacheLayout") -> None:
    """Reject KV cache geometries this connector cannot key correctly."""
    windowed = [group.layer_group_id for group in layout.groups if group.window_size is not None]
    if windowed:
        raise NotImplementedError(
            "The mooncake-store connector does not support sliding-window "
            f"attention (layer groups {windowed} declare a window size). A page's "
            "validity then depends on where the window sits, which is a property "
            "of the request that read it rather than of the tokens it holds, so "
            "content-addressed reuse across instances is not sound."
        )

    if not layout.groups:
        raise ValueError(
            "The KV cache layout describes no layer groups, so there is nothing "
            "for the mooncake-store connector to transfer."
        )

    if layout.has_bound_pools:
        raise NotImplementedError(
            "The mooncake-store connector does not support copy-based KV pool "
            "rebalancing for this model: its rebalancing arena holds pool groups "
            "with several pools, whose later pools have slot ids of their own "
            "that a page index does not address. Set "
            "kv_cache_config.kv_pool_rebalance_config.copy_based_rebalancing=False "
            "or kv_cache_config.enable_kv_pool_rebalance=False."
        )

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
with. Beam search and Mamba caches are rejected for all connectors in
`py_executor`, and so is speculative decoding outside the speculative-prefill-only
mode, so they are not repeated here. What is left for speculation is the
drafter: only one whose KV this connector keys and moves may run next to it.

Checks run at construction, before any request is admitted, so a bad deployment
fails at startup instead of after the first cache hit.
"""

import os
from typing import TYPE_CHECKING, Optional, Tuple

from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from ..kv_cache_layout import KvCacheLayout
    from .config import MooncakeStoreConnectorConfig

__all__ = [
    "validate_attention_dp_config",
    "validate_donation_budget",
    "validate_layout",
    "validate_llm_args",
    "validate_node_budget",
    "validate_speculative_config",
    "validate_staging_allocation",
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


def validate_attention_dp_config(
    llm_args: TorchLlmArgs, config: "MooncakeStoreConnectorConfig"
) -> None:
    """Reject aggregated ADP writers whose page indices can outlive a rollback."""
    transceiver = getattr(llm_args, "cache_transceiver_config", None)
    is_disagg = transceiver is not None and transceiver.backend is not None
    if llm_args.enable_attention_dp is True and config.role.saves and not is_disagg:
        raise NotImplementedError(
            "The mooncake-store connector does not support aggregated attention-DP "
            "serving with role 'producer' or 'both': a skipped generation pass can "
            "release pages without resetting the connector's page indices. Use a "
            "disaggregated context server, or a role that does not save KV."
        )


def validate_speculative_config(
    llm_args: TorchLlmArgs, config: "MooncakeStoreConnectorConfig"
) -> None:
    """Reject a drafter whose KV this connector cannot key or restore.

    Only one-model MTP and EAGLE3 keep their draft KV in the target pool, which
    is registered with the connector, with an established prompt lookahead the
    block keys cover. Any other drafter's state would be missing or stale after
    a restored prefix. Runs before the store is opened, since the cache managers
    that would otherwise refuse a separate draft KV cache are built after the
    connector.

    Args:
        llm_args: The engine arguments.
        config: The resolved connector configuration. A capacity-only role
            addresses no page, so its drafter does not matter.

    Raises:
        NotImplementedError: When a server that transfers KV runs a drafter
            other than one-model MTP or EAGLE3, or keeps the draft layers in a
            separate KV cache.
    """
    spec_config = getattr(llm_args, "speculative_config", None)
    if spec_config is None or config.capacity_only:
        return
    # Imported here: the speculative package pulls in every drafter, which a
    # process that imports this package without serving does not need.
    from tensorrt_llm._torch.speculative import (
        draft_prompt_lookahead,
        should_use_separate_draft_kv_cache,
    )

    mode = spec_config.spec_dec_mode
    if not (mode.is_mtp_one_model() or mode.is_eagle3_one_model()):
        raise NotImplementedError(
            f"The mooncake-store connector does not support speculative decoding "
            f"mode {mode.name}. Only one-model MTP and EAGLE3 keep their draft KV "
            "in the target KV cache with an established prompt lookahead, which "
            "the block keys cover; any other drafter's state would be missing or "
            "stale after a restored prefix. Run one-model MTP or EAGLE3 on a "
            "disaggregated context server, or use role 'capacity'."
        )
    if draft_prompt_lookahead(spec_config) is None:
        # Both admitted modes define it; kept so a future change cannot key
        # draft KV with a lookahead nobody established.
        raise NotImplementedError(
            f"The mooncake-store connector needs the prompt lookahead of "
            f"speculative decoding mode {mode.name}, which is not established."
        )
    if config.role.saves:
        # A pass whose runtime draft length is zero skips the draft forward,
        # yet its blocks would be published with draft KV it never wrote.
        # `max_concurrency` becomes a schedule only when `max_draft_len` is
        # already set at construction; one resolved later stays untranslated.
        if (
            spec_config.draft_len_schedule is not None
            or getattr(spec_config, "max_concurrency", None) is not None
        ):
            raise NotImplementedError(
                "The mooncake-store connector cannot save KV with a dynamic draft "
                "length (draft_len_schedule or max_concurrency): a batch above the "
                "schedule runs no draft forward, so its blocks would be published "
                "without the draft KV a reader restores. Drop the schedule, or use "
                "role 'consumer' or 'capacity'."
            )
        if (
            getattr(spec_config, "acceptance_rate_window_size", None)
            and getattr(spec_config, "acceptance_rate_threshold", None) is not None
        ):
            raise NotImplementedError(
                "The mooncake-store connector cannot save KV with the acceptance-rate "
                "speculation gate (acceptance_rate_window_size and "
                "acceptance_rate_threshold): once the gate disables speculation, "
                "passes run no draft forward, so their blocks would be published "
                "without draft KV. Drop the gate, or use role 'consumer' or 'capacity'."
            )
    if should_use_separate_draft_kv_cache(spec_config):
        raise NotImplementedError(
            "The mooncake-store connector does not support a separate draft KV "
            "cache: the draft layers would live in a cache the connector never "
            "sees, so a restored prefix would carry stale draft KV. Run on a "
            "disaggregated context server, where one-model draft layers share "
            "the target KV cache."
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


def _node_reading(ranks_on_node: int, segment_bytes: int) -> Tuple[Optional[int], int]:
    """The node's available memory and segment total, the same on every local rank.

    Each rank reads the kernel's figure, then the local ranks exchange it with
    the segment each of them lends. They take the smallest figure and the sum
    of the segments. The exchange is a collective, so no rank leaves it, and so
    none mounts its segment or pins staging, before every rank has read: a
    rank that read after a peer mounted would otherwise count that segment
    twice and refuse a deployment its peers accept. The sum counts each rank's
    own segment, which can differ between ranks (a rank whose donor stopped
    lending EGM lends none). `HfWeightLoader._get_local_available_host_memory`
    agrees on its reading the same way. A rank that cannot read makes every
    rank skip the check, as one rank alone would.

    Every local rank has to reach this call, as with the model loader's startup
    collectives: the checks before it depend only on `llm_args` and the local
    rank count, so they pass or fail on every rank alike. A rank that fails
    alone before this point leaves its peers waiting here.
    """
    # A failed read counts as unknown, so the peers waiting in the exchange
    # below are not stranded; an interruption is raised once it has joined.
    interrupted: Optional[BaseException] = None
    try:
        reading = _available_host_memory()
    except BaseException as exc:  # noqa: BLE001 - the peers wait in the exchange below
        if ranks_on_node <= 1:
            raise
        if not isinstance(exc, Exception):
            interrupted = exc
        logger.warning(
            "mooncake-store: reading available host memory failed, so the node "
            f"budget check is skipped: {type(exc).__name__}: {exc}"
        )
        reading = None
    if ranks_on_node <= 1:
        return reading, segment_bytes
    from tensorrt_llm._utils import local_mpi_comm

    shared = local_mpi_comm().allgather((reading, segment_bytes))
    if interrupted is not None:
        raise interrupted
    readings = [r for r, _ in shared]
    agreed = None if any(r is None for r in readings) else min(readings)
    return agreed, sum(s for _, s in shared)


def validate_node_budget(
    config: "MooncakeStoreConnectorConfig",
    *,
    ranks_on_node: Optional[int] = None,
    available_bytes: Optional[int] = None,
    may_encode_pages: bool = False,
    chain_bytes_per_rank: int = 0,
    host_tier_bytes_per_rank: int = 0,
) -> Optional[int]:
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
            smallest figure the local ranks read before any of them mounts or
            pins (a collective over the local ranks; see `_node_reading`). The
            same exchange sums the segments the local ranks lend. Passed in,
            every rank is taken to lend this rank's segment.
        may_encode_pages: Whether pages may go through the cache's cold-page
            codec, whose arenas are pinned staging of the same per-direction
            budget whether or not `stage_through_host` is set. Only the cache
            knows once it is built, so a caller that cannot rule it out passes
            True. Arenas larger than that budget, or opened although nothing
            was counted, are re-checked by `validate_staging_allocation`.

        chain_bytes_per_rank: Host memory each rank pins for the host-tier
            chain's staging or ring; see `HostChain.pinned_bytes`.
        host_tier_bytes_per_rank: Host memory each rank's KV cache host tier
            pins when its size is configured explicitly.
    Returns:
        The available host memory this decision used, taken before this
        server pins anything, or None: when the figure is unknowable, or when
        no local rank lends memory and this rank transfers no KV. The figure
        is read in every case, since the read is a collective. `validate_staging_allocation` checks against the same
        figure.
    """
    if ranks_on_node is None:
        ranks_on_node = _local_ranks()

    segment_per_rank = max(0, config.global_segment_size)
    # Read even when this rank claims nothing: the read is a collective over
    # the local ranks, and a peer that does claim waits in it.
    if available_bytes is None:
        available_bytes, segment_claim = _node_reading(ranks_on_node, segment_per_rank)
    else:
        segment_claim = ranks_on_node * segment_per_rank
    # Staging is pinned for the process's lifetime and comes out of the same
    # DRAM, so it belongs in the sum even when no segment is mounted.
    staging_claim = 0
    if config.stage_through_host or may_encode_pages:
        # One budget per direction, and a capacity-only rank opens neither.
        # `async_load` adds nothing: the load direction is either the
        # synchronous load pool or the load workers' pools splitting the same
        # budget, never both (see `MooncakeStoreConnectorWorker._open_staging`).
        # A cold-page codec's arenas take the same budget instead of the raw
        # pools. A pool raised to one page because its share is below one page
        # needs the layout, so `validate_staging_allocation` checks it before
        # pinning.
        directions = int(config.role.loads) + int(config.role.saves)
        staging_claim = ranks_on_node * directions * config.staging_buffer_bytes
    staging_claim += ranks_on_node * (
        max(0, chain_bytes_per_rank) + max(0, host_tier_bytes_per_rank)
    )

    claimed = segment_claim + staging_claim
    # A role that transfers KV is measured even when it claims nothing yet: a
    # cold-page codec it did not expect still opens pinned arenas once the
    # layout is known, and `validate_staging_allocation` needs this figure,
    # read before any rank pins, to check them.
    transfers = config.role.loads or config.role.saves
    if claimed <= 0 and not transfers:
        return None
    if claimed <= 0:
        return available_bytes
    if available_bytes is None:
        logger.warning(
            "mooncake-store: cannot read this node's available memory, so the "
            f"{claimed / _GIB:.1f} GiB the {ranks_on_node} rank(s) here claim "
            "for the pool is not checked against it."
        )
        return None

    budget = available_bytes - NODE_BUDGET_RESERVE_BYTES
    if claimed <= budget:
        logger.warning(
            f"mooncake-store: {ranks_on_node} rank(s) on this node will claim "
            f"{claimed / _GIB:.1f} GiB of host memory for the pool, within the "
            f"{budget / _GIB:.1f} GiB available after a "
            f"{NODE_BUDGET_RESERVE_BYTES / _GIB:.0f} GiB reserve."
        )
        return available_bytes

    affordable = (budget - staging_claim) // ranks_on_node
    if affordable > 0:
        remedy = (
            f"Lower segment_size to at most {affordable / _GIB:.1f} GiB, or run "
            "fewer ranks per node"
        )
        # Naming the staging knobs only where staging is pinned at all, and
        # stage_through_host only where it is what pins it.
        if not staging_claim:
            remedy += "."
        elif config.stage_through_host and not may_encode_pages:
            remedy += ", lower staging_buffer_bytes, or turn off stage_through_host."
        else:
            remedy += ", or lower staging_buffer_bytes."
    else:
        remedy = (
            f"Lending nothing would not be enough: the {staging_claim / _GIB:.1f} "
            f"GiB of pinned staging buffers alone overruns the budget. Run fewer "
            f"ranks per node or lower staging_buffer_bytes"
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
        f"{segment_claim / _GIB:.1f} GiB and pin "
        f"{staging_claim / _GIB:.1f} GiB of staging between them, "
        f"{claimed / _GIB:.1f} GiB in total, but only "
        f"{available_bytes / _GIB:.1f} GiB is available and "
        f"{NODE_BUDGET_RESERVE_BYTES / _GIB:.0f} GiB of that is reserved for "
        f"weights and the runtime's own host buffers. {remedy} "
        f"Contribution is per rank, so a server's demand on its node grows "
        f"with its parallelism."
    )


def _local_ranks() -> int:
    """Ranks of this server on this node: the local MPI communicator's size."""
    from tensorrt_llm._utils import local_mpi_size

    try:
        return max(1, local_mpi_size())
    except Exception:  # noqa: BLE001 - a missing communicator must not block startup
        return 1


def validate_staging_allocation(
    pinned_bytes: int,
    configured_bytes: int,
    *,
    segment_bytes: int,
    available_bytes: Optional[int],
    ranks_on_node: Optional[int] = None,
) -> None:
    """Redo the node check with the staging pools' real size, before any is pinned.

    `validate_node_budget` runs before the layout is known and counts
    `staging_buffer_bytes` per direction, or nothing when no staging was
    expected. A pool is never smaller than one page, so a share below one page
    (for example the budget split over many asynchronous load workers) pins
    more, as does a cold-page codec's arena whose half must hold one encoded
    page. A codec can also appear where startup ruled one out. Once the layout
    is known, the node total is recomputed with the real size.

    It is measured against the figure `validate_node_budget` read, not a fresh
    one: by now other ranks on the node may have pinned their own pools, and a
    fresh reading would count them twice. Every rank therefore reaches the same
    decision whatever order they pin in.

    Args:
        pinned_bytes: What this rank's staging pools will pin.
        configured_bytes: What `validate_node_budget` counted for them.
        segment_bytes: The segment each rank lends, also counted per rank.
        available_bytes: What `validate_node_budget` returned; None skips the
            check, as that function did.
        ranks_on_node: Ranks of this server sharing this physical node.
            Defaults to the local MPI communicator's size.

    Raises:
        ValueError: When the ranks here cannot pin that much and keep the reserve.
    """
    if pinned_bytes <= configured_bytes or available_bytes is None:
        return
    if ranks_on_node is None:
        ranks_on_node = _local_ranks()
    claimed = ranks_on_node * (max(0, segment_bytes) + pinned_bytes)
    budget = available_bytes - NODE_BUDGET_RESERVE_BYTES
    if claimed <= budget:
        return
    raise ValueError(
        f"mooncake-store: {ranks_on_node} rank(s) on this node would claim "
        f"{claimed / _GIB:.2f} GiB for segments and staging; staging alone is more than the "
        f"{ranks_on_node * configured_bytes / _GIB:.2f} GiB staging_buffer_bytes "
        "allows, because every staging pool or encoded arena holds at least one "
        f"whole page. Only {available_bytes / _GIB:.1f} GiB is available and "
        f"{NODE_BUDGET_RESERVE_BYTES / _GIB:.0f} GiB of that is reserved. Raise "
        "staging_buffer_bytes to at least one page per pool, lower "
        "async_load_workers or segment_size, or turn off stage_through_host."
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

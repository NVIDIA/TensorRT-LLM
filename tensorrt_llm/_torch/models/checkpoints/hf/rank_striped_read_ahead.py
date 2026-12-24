# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private host read-ahead primitives for Hugging Face SafeTensors."""

import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import psutil

from tensorrt_llm.logger import logger

# Work-assignment granularity across ranks; one extent stays with one issuer.
_CHUNK_SIZE = 256 * 1024 * 1024
# I/O and cancellation granularity within an extent; one pread reads this much.
_READ_SIZE = 8 * 1024 * 1024
# Maximum reader concurrency contributed by one node-local rank.
_WORKERS_PER_RANK = 16
# Maximum aggregate reader concurrency across the node-local load group.
_WORKERS_PER_LOAD_GROUP = 64
_HOST_MEMORY_HEADROOM_BYTES = 16 * 1024 * 1024 * 1024
_HOST_MEMORY_HEADROOM_FRACTION = 0.1
# Page-cache residency watch after the first pass. The page cache may release
# clean read-ahead pages before materialization consumes them: for example, a
# Lustre client discards the cached pages covered by DLM locks that it cancels
# once they age out of its lock LRU, which reads served from the page cache need
# not prevent. Materialization then faults the pages back in one mapping at a
# time, far slower than parallel preads. The node's major page faults (page
# faults that had to read from storage) reveal it, so the readers re-read their
# extents.
_RESIDENCY_POLL_SECONDS = 5.0
_REFRESH_MAJOR_FAULTS = 1024
_REFRESH_INITIAL_COOLDOWN_SECONDS = 10.0
_REFRESH_MAX_COOLDOWN_SECONDS = 60.0


@dataclass(frozen=True)
class ReadAheadExtent:
    path: str
    offset: int
    length: int


@dataclass(frozen=True)
class ReadAheadPlan:
    extents: tuple[ReadAheadExtent, ...]
    workers: int

    @property
    def assigned_bytes(self) -> int:
        return sum(extent.length for extent in self.extents)


def coordinate_error(communicator, phase: str, error: BaseException | None) -> RuntimeError | None:
    """Return the first rank error after one active-group consensus."""
    message = None if error is None else f"{type(error).__name__}: {error}"
    messages = (
        [message]
        if communicator is None or communicator.Get_size() == 1
        else communicator.allgather(message)
    )
    for rank, rank_error in enumerate(messages):
        if rank_error is not None:
            return RuntimeError(f"Rank {rank} failed during {phase}: {rank_error}")
    return None


def distribute_worker_budget(local_size: int) -> tuple[int, ...]:
    """Distribute an exact issuer budget as evenly as integer workers allow."""
    if local_size <= 0:
        raise ValueError("local_size must be positive")
    budget = min(_WORKERS_PER_LOAD_GROUP, local_size * _WORKERS_PER_RANK)
    workers, remainder = divmod(budget, local_size)
    return tuple(workers + (rank < remainder) for rank in range(local_size))


def build_local_plan(
    ranges: Sequence[tuple[str, int, int]],
    local_rank: int,
    local_size: int,
) -> ReadAheadPlan:
    """Assign every checkpoint extent, in ``ranges`` order, to exactly one node-local issuer."""
    if not 0 <= local_rank < local_size:
        raise ValueError("local rank and size must describe a valid group")

    extents = []
    for path, start, length in ranges:
        if length < 0:
            raise ValueError("checkpoint file sizes must be nonnegative")
        for offset in range(start, start + length, _CHUNK_SIZE):
            extents.append(ReadAheadExtent(path, offset, min(_CHUNK_SIZE, start + length - offset)))

    worker_counts = distribute_worker_budget(local_size)
    issuer_ranks = [rank for rank, workers in enumerate(worker_counts) if workers > 0]
    if not extents or local_rank not in issuer_ranks:
        return ReadAheadPlan((), 0)

    issuer_index = issuer_ranks.index(local_rank)
    local_extents = tuple(extents[issuer_index :: len(issuer_ranks)])
    workers = min(worker_counts[local_rank], len(local_extents))
    return ReadAheadPlan(local_extents, workers)


def _safe_relative_path(path: str) -> Path:
    return Path(*[part for part in Path(path.lstrip("/")).parts if part not in (".", "..")])


def _cgroup_paths() -> tuple[Path | None, Path | None]:
    unified_path = None
    memory_path = None
    try:
        lines = Path("/proc/self/cgroup").read_text().splitlines()
    except (OSError, UnicodeError):
        return unified_path, memory_path

    for line in lines:
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        hierarchy, controllers, relative_path = fields
        if hierarchy == "0" and not controllers:
            unified_path = _safe_relative_path(relative_path)
        if "memory" in controllers.split(","):
            memory_path = _safe_relative_path(relative_path)
    return unified_path, memory_path


def _walk_to_mount_root(path: Path, mount_root: Path):
    current = path
    while current == mount_root or mount_root in current.parents:
        yield current
        if current == mount_root:
            return
        current = current.parent


def _read_cgroup_value(path: Path, *, unlimited_threshold: int | None = None) -> int | None:
    try:
        value = path.read_text().strip()
        if value == "max":
            return None
        parsed = int(value)
    except (OSError, UnicodeError, ValueError):
        return None
    if unlimited_threshold is not None and parsed >= unlimited_threshold:
        return None
    return parsed


def _reclaimable_file_cache(stat_path: Path, unified: bool) -> int | None:
    """Return the file-backed page cache that a cgroup's `memory.stat` reports.

    The kernel reclaims these pages before the cgroup runs out of memory, so they are as
    available as the page cache that host memory accounting counts as available. cgroup v1
    reports them for the whole subtree, like `memory.usage_in_bytes`, in its `total_*`
    entries; cgroup v2 entries already cover the subtree. Returns None if `memory.stat`
    cannot be read.
    """
    try:
        lines = stat_path.read_text().splitlines()
    except (OSError, UnicodeError):
        return None
    stats = {}
    for line in lines:
        name, _, value = line.partition(" ")
        try:
            stats[name] = int(value)
        except ValueError:
            continue
    names = ("active_file", "inactive_file")
    if not unified and all(f"total_{name}" in stats for name in names):
        names = tuple(f"total_{name}" for name in names)
    return sum(max(0, stats.get(name, 0)) for name in names)


def _memory_protection(cgroup: Path) -> float | None:
    """Return the larger of a cgroup v2's `memory.min` and `memory.low`, infinite for `max`.

    A missing file, as for an entry that is not a cgroup or a cgroup without the memory
    controller, means no protection. Returns None if a file exists but cannot be read or parsed.
    """
    protection = 0.0
    for name in ("memory.min", "memory.low"):
        try:
            value = (cgroup / name).read_text().strip()
        except (FileNotFoundError, NotADirectoryError):
            continue
        except (OSError, UnicodeError):
            return None
        if value == "max":
            return math.inf
        try:
            protection = max(protection, int(value))
        except ValueError:
            return None
    return protection


def _protected_file_cache(cgroup: Path) -> int | None:
    """Return the page cache that a cgroup v2's children protect from its reclaim.

    Reclaim for the cgroup's limit leaves each child's memory up to the child's `memory.min`, and
    takes memory up to the child's `memory.low` only after all unprotected memory, such as the
    pages this process reads. Up to that protection, a child's file-backed page cache, the cache
    of the child on this process's path included, is not available under the cgroup's limit.
    Reclaim for a cgroup's own limit does not apply that cgroup's protection, so each limit only
    loses the protection of its cgroup's children. Returns None if the children cannot be
    listed, or a child's protection or the page cache it protects cannot be read.
    """
    try:
        children = list(cgroup.iterdir())
    except OSError:
        return None
    protected = 0
    for child in children:
        protection = _memory_protection(child)
        if protection is None:
            return None
        if protection > 0:
            file_cache = _reclaimable_file_cache(child / "memory.stat", unified=True)
            if file_cache is None:
                return None
            protected += int(min(protection, file_cache))
    return protected


def cgroup_available_host_memory() -> int | None:
    """Return the tightest remaining cgroup limit, including ancestors.

    Reclaimable file-backed page cache charged to a cgroup counts as available, except, on cgroup
    v2, the page cache that the cgroup's children protect. If that protection cannot be read,
    no page cache counts as available under the cgroup's limits.
    """
    unified_path, memory_path = _cgroup_paths()
    candidates: list[tuple[Path, Path, bool]] = []

    unified_root = Path("/sys/fs/cgroup")
    if unified_path is not None:
        candidates.append((unified_root / unified_path, unified_root, True))
    candidates.append((unified_root, unified_root, True))

    memory_root = Path("/sys/fs/cgroup/memory")
    if memory_path is not None:
        candidates.append((memory_root / memory_path, memory_root, False))
    # A cgroup namespace may expose the process cgroup directly at the mount
    # root even when /proc/self/cgroup reports its host-relative path.
    candidates.append((memory_root, memory_root, False))

    available = []
    seen = set()
    for leaf, mount_root, unified in candidates:
        for path in _walk_to_mount_root(leaf, mount_root):
            key = (path, unified)
            if key in seen:
                continue
            seen.add(key)
            if unified:
                current = _read_cgroup_value(path / "memory.current")
                limits = (
                    _read_cgroup_value(path / "memory.max"),
                    _read_cgroup_value(path / "memory.high"),
                )
            else:
                current = _read_cgroup_value(path / "memory.usage_in_bytes")
                limits = (
                    _read_cgroup_value(path / "memory.limit_in_bytes", unlimited_threshold=1 << 60),
                )
            finite_limits = [limit for limit in limits if limit is not None]
            if current is None or not finite_limits:
                continue
            reclaimable = _reclaimable_file_cache(path / "memory.stat", unified) or 0
            if unified:
                protected = _protected_file_cache(path)
                reclaimable = 0 if protected is None else reclaimable - protected
            in_use = max(0, current - max(0, reclaimable))
            available.extend(max(0, limit - in_use) for limit in finite_limits)

    return min(available) if available else None


@dataclass(frozen=True)
class CgroupMemoryConstraint:
    key: tuple[str, str]
    available_bytes: int
    hard_available_bytes: int | None = None


@dataclass(frozen=True)
class CgroupMemorySnapshot:
    host_available: int
    ancestors: tuple[tuple[str, str], ...]
    constraints: tuple[CgroupMemoryConstraint, ...]
    verified: bool
    unreadable_limit: bool = False


def _has_parent_traversal(raw_path: str) -> bool:
    return ".." in raw_path.replace("\\", "/").split("/")


def _unescape_mountinfo_field(field: str) -> str:
    result: list[str] = []
    i = 0
    length = len(field)
    while i < length:
        if (
            field[i] == "\\"
            and i + 3 < length
            and all(c in "01234567" for c in field[i + 1 : i + 4])
        ):
            result.append(chr(int(field[i + 1 : i + 4], 8)))
            i += 4
        else:
            result.append(field[i])
            i += 1
    return "".join(result)


def _parse_cgroup_mounts(
    mountinfo_path: Path = Path("/proc/self/mountinfo"),
) -> tuple[tuple[str, Path] | None, tuple[str, Path] | None, str]:
    """Return ``(v2_mount, v1_memory_mount, status)`` from Linux ``mountinfo``.

    Each mount entry is ``(fs_root, mount_point)``. ``status`` is ``"ok"``, ``"missing"``, or
    ``"unreadable"``. Later mounts at the same mount point shadow earlier ones.
    """
    try:
        lines = mountinfo_path.read_text().splitlines()
    except FileNotFoundError:
        return None, None, "missing"
    except (OSError, UnicodeError):
        return None, None, "unreadable"
    active_by_mp: dict[Path, tuple[str, str, set[str]]] = {}
    for line in lines:
        before_sep, sep, after_sep = line.partition(" - ")
        if not sep:
            continue
        left = before_sep.split()
        right = after_sep.split()
        if len(left) < 5 or len(right) < 3:
            continue
        fs_root = _unescape_mountinfo_field(left[3])
        mount_point = Path(_unescape_mountinfo_field(left[4]))
        fs_type = right[0]
        super_opts = set(right[2].split(","))
        active_by_mp[mount_point] = (fs_type, fs_root, super_opts)

    def _mount_priority(mount_point: Path, fs_root: str, default_mp: Path) -> tuple[int, int]:
        return (1 if fs_root == "/" else 0, 1 if mount_point == default_mp else 0)

    v2_mount: tuple[str, Path] | None = None
    v2_prio = (-1, -1)
    v1_memory_mount: tuple[str, Path] | None = None
    v1_prio = (-1, -1)
    for mount_point, (fs_type, fs_root, super_opts) in active_by_mp.items():
        if fs_type == "cgroup2":
            prio = _mount_priority(mount_point, fs_root, Path("/sys/fs/cgroup"))
            if prio > v2_prio:
                v2_mount = (fs_root, mount_point)
                v2_prio = prio
        elif fs_type == "cgroup" and "memory" in super_opts:
            prio = _mount_priority(mount_point, fs_root, Path("/sys/fs/cgroup/memory"))
            if prio > v1_prio:
                v1_memory_mount = (fs_root, mount_point)
                v1_prio = prio
    return v2_mount, v1_memory_mount, "ok"


def _read_cgroup_stat_field(stat_path: Path, field_name: str) -> int | None:
    try:
        lines = stat_path.read_text().splitlines()
    except (OSError, UnicodeError):
        return None
    for line in lines:
        name, _, value = line.partition(" ")
        if name == field_name:
            try:
                parsed = int(value)
            except ValueError:
                return None
            return parsed if parsed >= 0 else None
    return None


def _read_cgroup_limit_state(
    path: Path, *, unlimited_threshold: int | None = None
) -> tuple[str, int | None]:
    """Distinguish finite, unlimited, missing, and unreadable cgroup limit files."""
    try:
        raw = path.read_text().strip()
    except (FileNotFoundError, NotADirectoryError):
        return "missing", None
    except (OSError, UnicodeError):
        return "unreadable", None
    if raw == "max":
        return "unlimited", None
    try:
        parsed = int(raw)
    except ValueError:
        return "unreadable", None
    if parsed < 0:
        return "unreadable", None
    if unlimited_threshold is not None and parsed >= unlimited_threshold:
        return "unlimited", None
    return "finite", parsed


def _canonical_cgroup_path(fs_root: str, rel_from_mount: Path) -> str:
    base = _safe_relative_path(fs_root)
    combined = base / rel_from_mount if str(rel_from_mount) not in ("", ".") else base
    parts = [part for part in combined.parts if part not in ("", ".")]
    return "/" + "/".join(parts) if parts else "/"


def cgroup_memory_snapshot(
    *,
    mountinfo_path: Path = Path("/proc/self/mountinfo"),
    cgroup_proc_path: Path = Path("/proc/self/cgroup"),
    host_available: int | None = None,
) -> CgroupMemorySnapshot:
    """Return physical host available RAM and per-ancestor cgroup headroom with verification status.

    ``verified`` is True only when ``mountinfo``, ``/proc/self/cgroup``, and every ancestor's memory
    limits, current usage, and protected file cache are readable all the way to the true host cgroup
    hierarchy root (``fs_root == "/"``, no ``..`` path traversal, and for cgroup v2 no ``memory.max``
    / ``memory.high`` at the mount root, which indicates a private cgroup namespace).

    ``unreadable_limit`` is True when an ancestor limit or usage file within the hierarchy fails to
    read/parse or when ``/proc/self/cgroup`` reports ``..`` traversal outside the visible mount, so
    admission can fail closed instead of assuming hidden ancestors have headroom.
    """
    phys_avail = (
        int(psutil.virtual_memory().available) if host_available is None else int(host_available)
    )
    try:
        cgroup_lines = cgroup_proc_path.read_text().splitlines()
    except FileNotFoundError:
        return CgroupMemorySnapshot(phys_avail, (), (), False, False)
    except (OSError, UnicodeError):
        return CgroupMemorySnapshot(phys_avail, (), (), False, True)

    unified_raw: str | None = None
    memory_raw: str | None = None
    for line in cgroup_lines:
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        hierarchy, controllers, relative_path = fields
        if hierarchy == "0" and not controllers:
            unified_raw = relative_path
        if "memory" in controllers.split(","):
            memory_raw = relative_path

    v2_mount, v1_mount, mountinfo_status = _parse_cgroup_mounts(mountinfo_path)
    if mountinfo_status == "unreadable":
        return CgroupMemorySnapshot(phys_avail, (), (), False, True)
    if mountinfo_status != "ok" or (unified_raw is None and memory_raw is None):
        return CgroupMemorySnapshot(phys_avail, (), (), False, False)

    ancestors: list[tuple[str, str]] = []
    constraints: list[CgroupMemoryConstraint] = []
    seen_ancestors: set[tuple[str, str]] = set()
    verified = True
    unreadable_limit = False

    hierarchies: list[tuple[str, str | None, tuple[str, Path] | None, bool]] = [
        ("v2", unified_raw, v2_mount, True),
        ("v1", memory_raw, v1_mount, False),
    ]
    for kind, raw_rel, mount_info, unified in hierarchies:
        if raw_rel is None:
            continue
        if _has_parent_traversal(raw_rel):
            # A cgroup path containing ".." lies outside this cgroup namespace mount, so its
            # actual cgroup and ancestor limits cannot be inspected.
            verified = False
            unreadable_limit = True
            continue
        if mount_info is None:
            verified = False
            continue
        fs_root, mount_root = mount_info
        if _has_parent_traversal(fs_root):
            verified = False
            unreadable_limit = True
            continue
        canonical_root = _canonical_cgroup_path(fs_root, Path("."))
        rel_path = _safe_relative_path(raw_rel)
        if canonical_root != "/":
            # Non-root bind mount hides ancestors above fs_root; still inspect visible ancestors
            # so unreadable limits within the container mount fail closed.
            verified = False
            fs_root_rel = _safe_relative_path(fs_root)
            try:
                stripped = rel_path.relative_to(fs_root_rel)
                candidate_leaf = mount_root / stripped
            except ValueError:
                candidate_leaf = mount_root / rel_path
            leaf = candidate_leaf if candidate_leaf.is_dir() else mount_root
        else:
            # Per Linux cgroup v2 docs, the true host root never exposes memory.max/memory.high.
            # Their presence at mount_root indicates a private cgroup namespace root remounted at
            # "/", which hides parent limits outside the namespace. Similarly, a cgroup v1 mount
            # root with a finite memory.limit_in_bytes is a private namespace root, not host root.
            if unified and (
                (mount_root / "memory.max").exists() or (mount_root / "memory.high").exists()
            ):
                verified = False
            elif not unified:
                root_state, _ = _read_cgroup_limit_state(
                    mount_root / "memory.limit_in_bytes", unlimited_threshold=1 << 60
                )
                if root_state == "finite":
                    verified = False
            leaf = mount_root / rel_path
            if not leaf.is_dir():
                verified = False
                unreadable_limit = True
                continue
        if not leaf.is_dir():
            verified = False
            continue
        v1_visible_min_limit: int | None = None
        v1_leaf_hier_limit: int | None = None
        v1_leaf_current: int | None = None
        v1_leaf_in_use: int | None = None
        v1_leaf_key: tuple[str, str] | None = None
        for path in _walk_to_mount_root(leaf, mount_root):
            rel_from_mount = path.relative_to(mount_root)
            canonical = _canonical_cgroup_path(fs_root, rel_from_mount)
            key = (kind, canonical)
            if key in seen_ancestors:
                continue
            seen_ancestors.add(key)
            ancestors.append(key)
            if unified:
                limit_states = (
                    _read_cgroup_limit_state(path / "memory.max"),
                    _read_cgroup_limit_state(path / "memory.high"),
                )
            else:
                limit_states = (
                    _read_cgroup_limit_state(
                        path / "memory.limit_in_bytes", unlimited_threshold=1 << 60
                    ),
                )
            if any(state == "unreadable" for state, _ in limit_states):
                verified = False
                unreadable_limit = True
                continue
            finite_limits = [
                val for state, val in limit_states if state == "finite" and val is not None
            ]
            if not unified and finite_limits:
                min_here = min(finite_limits)
                v1_visible_min_limit = (
                    min_here
                    if v1_visible_min_limit is None
                    else min(v1_visible_min_limit, min_here)
                )
            if not unified and path == leaf:
                hier = _read_cgroup_stat_field(path / "memory.stat", "hierarchical_memory_limit")
                if hier is not None and hier < (1 << 60):
                    v1_leaf_hier_limit = hier
                    v1_leaf_key = key
            if not finite_limits:
                if canonical != "/" and all(state == "missing" for state, _ in limit_states):
                    if not unified or (path / "memory.current").exists():
                        verified = False
                        unreadable_limit = True
                if not unified and path == leaf and v1_leaf_hier_limit is not None:
                    cur_state, current = _read_cgroup_limit_state(path / "memory.usage_in_bytes")
                    if cur_state == "finite" and current is not None:
                        reclaimable = _reclaimable_file_cache(path / "memory.stat", False) or 0
                        v1_leaf_current = current
                        v1_leaf_in_use = max(0, current - max(0, reclaimable))
                continue
            cur_file = path / ("memory.current" if unified else "memory.usage_in_bytes")
            cur_state, current = _read_cgroup_limit_state(cur_file)
            if cur_state != "finite" or current is None:
                verified = False
                unreadable_limit = True
                continue
            reclaimable = _reclaimable_file_cache(path / "memory.stat", unified)
            if reclaimable is None:
                verified = False
                reclaimable = 0
            elif unified:
                protected = _protected_file_cache(path)
                if protected is None:
                    verified = False
                    reclaimable = 0
                else:
                    reclaimable -= protected
            in_use = max(0, current - max(0, reclaimable))
            if not unified and path == leaf:
                v1_leaf_current = current
                v1_leaf_in_use = in_use
            avail = min(max(0, limit - in_use) for limit in finite_limits)
            hard_avail = min(max(0, limit - current) for limit in finite_limits)
            constraints.append(
                CgroupMemoryConstraint(
                    key=key,
                    available_bytes=avail,
                    hard_available_bytes=hard_avail,
                )
            )
        if (
            not unified
            and v1_leaf_hier_limit is not None
            and (v1_visible_min_limit is None or v1_leaf_hier_limit < v1_visible_min_limit)
        ):
            # A tighter hierarchical_memory_limit proves a finite ancestor exists outside this mount.
            verified = False
            if (
                v1_leaf_key is not None
                and v1_leaf_current is not None
                and v1_leaf_in_use is not None
            ):
                constraints.append(
                    CgroupMemoryConstraint(
                        key=v1_leaf_key,
                        available_bytes=max(0, v1_leaf_hier_limit - v1_leaf_in_use),
                        hard_available_bytes=max(0, v1_leaf_hier_limit - v1_leaf_current),
                    )
                )

    return CgroupMemorySnapshot(
        host_available=phys_avail,
        ancestors=tuple(ancestors),
        constraints=tuple(constraints),
        verified=verified,
        unreadable_limit=unreadable_limit,
    )


def effective_available_host_memory() -> int:
    """Return the host memory this process can still use.

    This is the host's available memory, capped by `cgroup_available_host_memory`. Checkpoint
    loading checks rank-striped read-ahead, its refreshes and the raw HF weight cache against
    it, and KV cache manager V2 sizes its automatic pinned host tier with it, so the page cache
    that the cgroup accounting counts as available also counts for that tier.
    """
    host_available = psutil.virtual_memory().available
    cgroup_available = cgroup_available_host_memory()
    return host_available if cgroup_available is None else min(host_available, cgroup_available)


def memory_admission(checkpoint_bytes: int, available_bytes: int) -> tuple[bool, int]:
    """Reserve startup headroom before admitting a full-file read-ahead."""
    headroom = max(
        _HOST_MEMORY_HEADROOM_BYTES, int(available_bytes * _HOST_MEMORY_HEADROOM_FRACTION)
    )
    return checkpoint_bytes <= max(0, available_bytes - headroom), headroom


def close_node_communicator(node_communicator) -> None:
    if node_communicator is not None:
        node_communicator.Free()


def node_major_page_faults() -> int | None:
    """Return the node's major page fault count, or None where it is unavailable."""
    try:
        with open("/proc/vmstat") as vmstat:
            for line in vmstat:
                name, _, value = line.partition(" ")
                if name == "pgmajfault":
                    return int(value)
    except (OSError, ValueError):
        return None
    return None


class RankStripedReadAheadSession:
    """Own background POSIX reads and their node-local communicator."""

    def __init__(
        self,
        active_communicator,
        node_communicator,
        plan: ReadAheadPlan,
        *,
        checkpoint_bytes: int,
    ) -> None:
        self._active_communicator = active_communicator
        self._node_communicator = node_communicator
        self._plan = plan
        self._checkpoint_bytes = checkpoint_bytes
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._file_descriptors: dict[str, int] = {}
        self._read_error: BaseException | None = None
        self._closed = False

        try:
            for path in {extent.path for extent in plan.extents}:
                self._file_descriptors[path] = os.open(path, os.O_RDONLY)
        except Exception:
            self._close_file_descriptors()
            raise

    def start(self) -> "RankStripedReadAheadSession":
        if not self._plan.extents:
            return self
        self._thread = threading.Thread(
            target=self._run, name="trtllm-rank-striped-read-ahead", daemon=True
        )
        try:
            self._thread.start()
        except Exception:
            self._thread = None
            self._close_file_descriptors()
            raise
        return self

    def _read_extent(self, extent: ReadAheadExtent) -> int:
        file_descriptor = self._file_descriptors[extent.path]
        offset = extent.offset
        remaining = extent.length
        completed = 0
        while remaining > 0 and not self._cancel.is_set():
            read_size = min(remaining, _READ_SIZE)
            data = os.pread(file_descriptor, read_size, offset)
            if not data:
                raise OSError(
                    f"Unexpected EOF while reading {extent.path} at byte offset {offset}."
                )
            bytes_read = len(data)
            offset += bytes_read
            remaining -= bytes_read
            completed += bytes_read
        return completed

    def _run(self) -> None:
        try:
            with ThreadPoolExecutor(max_workers=self._plan.workers) as executor:
                self._read_pass(executor, self._plan.extents)
                self._refresh_dropped_pages(executor)
        except Exception as error:
            self._read_error = error

    def _read_pass(self, executor: ThreadPoolExecutor, extents: Sequence[ReadAheadExtent]) -> None:
        futures = [executor.submit(self._read_extent, extent) for extent in extents]
        try:
            for future in as_completed(futures):
                if self._cancel.is_set():
                    for pending in futures:
                        pending.cancel()
                    break
                future.result()
        except Exception:
            self._cancel.set()
            for future in futures:
                future.cancel()
            raise

    def _refresh_dropped_pages(self, executor: ThreadPoolExecutor) -> None:
        """Refresh this rank's extents after fault bursts, with increasing cooldowns.

        After the first pass the checkpoint is in the page cache, so
        materialization faults pages in from storage only if the cache dropped
        some. Every node-local rank watches the same node-wide counter, so a
        fault burst that every rank sees makes the ranks re-read the whole
        checkpoint between them. Cooldowns limit repeated reads without ending
        monitoring, so a late burst can still trigger a refresh. Faults remain
        measured over the same polling window during the cooldown. Each refresh
        also requires admission for the full checkpoint, since all node-local
        readers can refresh their disjoint extents against the same memory pool.
        """
        baseline = node_major_page_faults()
        if baseline is None:
            return
        pending_faults = 0
        next_refresh_at = 0.0
        cooldown = _REFRESH_INITIAL_COOLDOWN_SECONDS
        warned_at_limit = False
        warned_memory_deferred = False
        while not self._cancel.wait(_RESIDENCY_POLL_SECONDS):
            faults = node_major_page_faults()
            if faults is None:
                return
            new_faults = faults - baseline
            baseline = faults
            if new_faults >= _REFRESH_MAJOR_FAULTS:
                # Retain one qualifying burst until a refresh is allowed. Do
                # not accumulate subthreshold polls over the longer cooldown.
                pending_faults = max(pending_faults, new_faults)
            if not pending_faults or time.monotonic() < next_refresh_at:
                continue

            try:
                available_memory = effective_available_host_memory()
            except (OSError, ValueError, psutil.Error) as error:
                if not warned_memory_deferred:
                    logger.warning(
                        "Rank-striped read-ahead: refresh deferred; "
                        f"could not read available host memory: {error}."
                    )
                    warned_memory_deferred = True
                continue
            admitted, headroom = memory_admission(self._checkpoint_bytes, available_memory)
            if not admitted:
                if not warned_memory_deferred:
                    logger.warning(
                        "Rank-striped read-ahead: refresh deferred by admission budget; "
                        f"checkpoint bytes ({self._checkpoint_bytes}), available host memory "
                        f"({available_memory}), headroom ({headroom})."
                    )
                    warned_memory_deferred = True
                continue
            warned_memory_deferred = False
            if self._cancel.is_set():
                return

            logger.info(
                f"Rank-striped read-ahead: {pending_faults} new major page "
                f"faults on this node; re-reading {len(self._plan.extents)} extents."
            )
            self._read_pass(executor, self._plan.extents)
            if self._cancel.is_set():
                return
            pending_faults = 0
            refreshed = node_major_page_faults()
            baseline = baseline if refreshed is None else refreshed
            next_refresh_at = time.monotonic() + cooldown
            if cooldown == _REFRESH_MAX_COOLDOWN_SECONDS and not warned_at_limit:
                logger.warning(
                    "Rank-striped read-ahead: refresh cooldown reached "
                    f"{cooldown:g} seconds; further refreshes remain rate-limited until finish()."
                )
                warned_at_limit = True
            cooldown = min(2 * cooldown, _REFRESH_MAX_COOLDOWN_SECONDS)

    def _close_file_descriptors(self) -> BaseException | None:
        first_error = None
        for file_descriptor in self._file_descriptors.values():
            try:
                os.close(file_descriptor)
            except OSError as error:
                if first_error is None:
                    first_error = error
        self._file_descriptors.clear()
        return first_error

    def _close_resources(self) -> BaseException | None:
        if self._closed:
            return None
        self._closed = True
        first_error = self._close_file_descriptors()
        try:
            close_node_communicator(self._node_communicator)
        except Exception as error:
            if first_error is None:
                first_error = error
        return first_error

    def cancel_and_close(self) -> BaseException | None:
        if self._closed:
            return None
        first_error = self.cancel_reads()
        try:
            close_node_communicator(self._node_communicator)
        except Exception as error:
            if first_error is None:
                first_error = error
        self._closed = True
        return first_error

    def cancel_reads(self) -> BaseException | None:
        """Stop background work while leaving the node communicator usable."""
        self._cancel.set()
        if self._thread is not None:
            self._thread.join()
        return self._close_file_descriptors()

    def finish(self, body_error: BaseException | None) -> RuntimeError | None:
        """Stop advisory work once every rank finishes materialization."""
        coordinated_body_error = coordinate_error(
            self._active_communicator, "rank-striped model materialization", body_error
        )

        # Once the slowest rank has materialized its weights, further reads
        # cannot improve first-token latency. Bound the remaining I/O volume
        # to the currently executing small pread on each worker; synchronous
        # storage latency itself is not cancellable here.
        self._cancel.set()
        if self._thread is not None:
            self._thread.join()

        coordinated_read_error = coordinate_error(
            self._active_communicator, "rank-striped background read-ahead", self._read_error
        )
        cleanup_error = self._close_resources()
        coordinated_cleanup_error = coordinate_error(
            self._active_communicator, "rank-striped cleanup", cleanup_error
        )

        if coordinated_body_error is not None:
            raise coordinated_body_error
        if coordinated_cleanup_error is not None:
            raise coordinated_cleanup_error
        return coordinated_read_error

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
"""Opt-in Mooncake store KV tier: a KVCMv2 last cache level whose slots are Mooncake store objects.

With ``TLLM_KV_STORE_TIER=mooncake`` the KV cache manager appends a store level after its local
host level. KVCMv2 keeps the slot accounting and every policy (eviction, promotion, the stage
agreement); only the level's bytes live elsewhere: one hard-pinned Mooncake object per slot, on the
segments of ``trtllm-serve mooncake_provider`` processes, allocated once at bring-up and rewritten
in place (the master's same key, same size upsert reuses the object's buffers; only a put retried
after a failed transfer allocates again, counted in the stats line). The objects are private to
this process and rank:
``<key_prefix>/kvl/v1/<job>.<host>.<pid>/r<rank>/g<pool group>/<slot>``.

Knobs (environment, read on the context server's ranks):

* ``TLLM_KV_STORE_TIER``: ``mooncake`` turns the tier on; unset, empty or ``0`` leaves it off.
* ``TLLM_KV_STORE_TIER_CONFIG``: the store config (``mooncake`` and optional ``blob`` sections,
  ``blob/mooncake_setup.load_store_config``).
* ``TLLM_KV_STORE_TIER_PROVIDERS``: the providers' ready files, comma-separated; entry ``i`` is the
  provider on NUMA node ``i``, which the ranks whose GPU sits on that node prefer. With more than
  one provider, a rank whose NUMA node has no entry is refused.
* ``TLLM_KV_STORE_TIER_SEGMENT``: the segment (a provider's ``host:port``) this process prefers,
  in place of the one its NUMA node picks.
* ``TLLM_KV_STORE_TIER_GIB``: the store quota per rank (required).
* ``TLLM_KV_STORE_TIER_RESERVE_GIB``: host-level bytes per rank kept free by demoting ahead
  (default 2).
* ``TLLM_KV_STORE_TIER_WAIT_S``: how long to wait for the ready files (default 900).
* ``TLLM_KV_STORE_TIER_SLACK``: allocator slack of a provider's segment (default 0.01).
* ``TLLM_KV_STORE_TIER_PREALLOCATE``: ``1`` (default) allocates every slot object at bring-up.
* ``TLLM_KV_STORE_TIER_ALLOW_TCP``: ``1`` admits the ``tcp`` protocol (tests only).
* ``TLLM_KV_STORE_TIER_PUT_THREADS``: the IO's threads that take puts (and a waiting get first),
  1 to 32 (default 3).
* ``TLLM_KV_STORE_TIER_GET_THREADS``: the IO's threads that take gets only, 1 to 32 (default 2).
* ``TLLM_KV_STORE_TIER_ROWS_PER_CALL``: the most rows in one store call, 1 to 4096 (default 256);
  KVCMv2 never submits more than 4096 rows in one op.
* ``TLLM_KV_STORE_TIER_STAGING_GIB``: the pinned host ring that GPU pages pass through to and from
  the store, per rank, in GiB up to 16 (default: KVCMv2's, 64 MiB or three cold pages if larger).
* ``TLLM_KV_STORE_TIER_RETRY_BUDGET_S``: how long a store call retries its transient answers,
  counted from its first answer (default 5).
* ``TLLM_KV_STORE_TIER_FAULT_MODE``: what a failed store row does at runtime. ``abort`` (default)
  ends the process. ``degrade`` keeps it serving: a failed put loses its pages (the slot is never
  read back, as if the page had been evicted), the bytes of a failed get are invalid, the op still
  completes, and KVCMv2 (which reads the same knob) stops a reuse match before a store page whose
  put failed or is not confirmed yet, and before every store page for ``BREAKER_S`` seconds after a
  put failed, so those prefixes are recomputed instead of read. A get already queued when the store
  fails still delivers invalid bytes (counted, logged as an error).
* ``TLLM_KV_STORE_TIER_BREAKER_S``: with ``degrade``, how long after a failed put the IO fails every
  put at once (no store call) and KVCMv2 reuses no store page (default 30; 0: no breaker).
* ``TLLM_KV_STORE_TIER_STRIPE``: ``1`` stripes each rank's objects over several providers (default
  ``0``: one preferred segment per rank). ``TLLM_KV_STORE_TIER_PROVIDERS`` then lists, per NUMA node
  and comma-separated as before, the ``|``-separated ready files of that node's stripe (for example
  ``a_s0|b_s0|c_s0,a_s1|b_s1|c_s1``), and ``TLLM_KV_STORE_TIER_SEGMENT`` may name a ``|``-separated
  stripe. A rank splits its quota over its stripe in proportion to the providers' bytes; each slot
  object prefers exactly one stripe segment, the slots interleaved (``stripePlacement.h``).
* ``TLLM_KV_STORE_TIER_STRIPE_SERVERS``: with striping, how many servers (each with its own ranks)
  share these providers, 1 to 1024 (default 1). Above 1, each server's rank 0 writes its asks per
  segment as a claim file, and every rank waits for the claims of that many servers of this job and
  refuses an overcommit over all of them. A claim file stays after its server ends, cleanly or not,
  and is counted by every later check of the same job (``SLURM_JOB_ID``, else ``local``): a server
  restarted within one job, and runs outside Slurm, need a fresh claims directory.
* ``TLLM_KV_STORE_TIER_STRIPE_CLAIMS_DIR``: where the claim files go (default
  ``store_tier_claims`` next to the first provider ready file).

The two ``STRIPE_SERVERS`` / ``STRIPE_CLAIMS_DIR`` knobs apply only with
``TLLM_KV_STORE_TIER_STRIPE=1``; set without it, they are refused.

A clean shutdown removes this process's objects by name. A process that ends otherwise (an abort,
a kill) leaves them in the master until the master exits, and they keep their providers' memory:
run one master per job, so that a restarted server never meets a full store.

The tier refuses the remote host tier, a KV connector and KV pool rebalancing
(``refuse_conflicts``), and a cold-page codec, a disk tier or a missing local host tier
(``plan_tier``). Any bring-up failure raises on every rank; at runtime a store error ends the
process (the IO's fatal path), unless ``TLLM_KV_STORE_TIER_FAULT_MODE=degrade``.
"""

from __future__ import annotations

import json
import os
import re
import socket
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable, Optional

from tensorrt_llm.logger import logger

from . import remote_host_tier

TIER_ENV = "TLLM_KV_STORE_TIER"
CONFIG_ENV = "TLLM_KV_STORE_TIER_CONFIG"
PROVIDERS_ENV = "TLLM_KV_STORE_TIER_PROVIDERS"
SEGMENT_ENV = "TLLM_KV_STORE_TIER_SEGMENT"
GIB_ENV = "TLLM_KV_STORE_TIER_GIB"
RESERVE_GIB_ENV = "TLLM_KV_STORE_TIER_RESERVE_GIB"
WAIT_S_ENV = "TLLM_KV_STORE_TIER_WAIT_S"
SLACK_ENV = "TLLM_KV_STORE_TIER_SLACK"
PREALLOCATE_ENV = "TLLM_KV_STORE_TIER_PREALLOCATE"
ALLOW_TCP_ENV = "TLLM_KV_STORE_TIER_ALLOW_TCP"
PUT_THREADS_ENV = "TLLM_KV_STORE_TIER_PUT_THREADS"
GET_THREADS_ENV = "TLLM_KV_STORE_TIER_GET_THREADS"
ROWS_PER_CALL_ENV = "TLLM_KV_STORE_TIER_ROWS_PER_CALL"
STAGING_GIB_ENV = "TLLM_KV_STORE_TIER_STAGING_GIB"
RETRY_BUDGET_S_ENV = "TLLM_KV_STORE_TIER_RETRY_BUDGET_S"
# Also read by KVCMv2's store level (storeLevel.cpp), which must run the same mode as the IO.
FAULT_MODE_ENV = "TLLM_KV_STORE_TIER_FAULT_MODE"
BREAKER_S_ENV = "TLLM_KV_STORE_TIER_BREAKER_S"
STRIPE_ENV = "TLLM_KV_STORE_TIER_STRIPE"
STRIPE_SERVERS_ENV = "TLLM_KV_STORE_TIER_STRIPE_SERVERS"
STRIPE_CLAIMS_DIR_ENV = "TLLM_KV_STORE_TIER_STRIPE_CLAIMS_DIR"
JOB_ENV = "SLURM_JOB_ID"

TIER_VALUE = "mooncake"
LABEL = "mooncake"
LOG_PREFIX = "[store_tier]"
DEFAULT_RESERVE_GIB = 2.0
DEFAULT_WAIT_S = 900.0
DEFAULT_SLACK = 0.01
DEFAULT_PUT_THREADS = 3
DEFAULT_GET_THREADS = 2
DEFAULT_ROWS_PER_CALL = 256
# The store worker's own defaults (StoreLevelIoOptions).
DEFAULT_RETRY_BUDGET_S = 5.0
DEFAULT_BREAKER_S = 30.0
FAULT_ABORT = "abort"
FAULT_DEGRADE = "degrade"
FAULT_MODES = (FAULT_ABORT, FAULT_DEGRADE)
MAX_IO_THREADS = 32
# KVCMv2 cuts its rows into ops of at most this many, so a larger call never happens.
MAX_ROWS_PER_CALL = 4096
MAX_STAGING_BYTES = 16 << 30
STATS_INTERVAL_S = 60.0
# KVCMv2 sizes a store level in whole 2 MiB granules.
QUOTA_GRANULARITY = 2 << 20
# The store calls are zero copy; a larger SDK local buffer only pins host memory on the CTX node.
MAX_LOCAL_BUFFER_BYTES = 64 << 20
CLOSE_TIMEOUT_S = 30.0
KEY_FORMAT_VERSION = 1
STRIPE_SEPARATOR = "|"
# The store worker's kMaxStripeSegments.
MAX_STRIPE_SEGMENTS = 64
MAX_STRIPE_SERVERS = 1024
CLAIMS_DIR_NAME = "store_tier_claims"

_GIB = 1 << 30
_POLL_S = 1.0
_NAME_PART = re.compile(r"[^A-Za-z0-9_-]")


def _is_set(env: Mapping[str, str], name: str) -> bool:
    return env.get(name, "").strip() not in ("", "0")


def tier_requested(env: Mapping[str, str] = os.environ) -> bool:
    """Whether ``TLLM_KV_STORE_TIER`` turns the store tier on.

    Raises:
        ValueError: A value other than ``mooncake``, empty or ``0``.
    """
    text = env.get(TIER_ENV, "").strip()
    if text in ("", "0"):
        return False
    if text == TIER_VALUE:
        return True
    raise ValueError(
        f"{LOG_PREFIX} {TIER_ENV}={text!r}: use {TIER_VALUE!r} to enable the store tier, or unset it"
    )


def refuse_conflicts(llm_args: Any, env: Mapping[str, str] = os.environ) -> None:
    """Refuses, when the store tier is requested, what it cannot run with: the remote host tier
    (importer or lender), a KV connector and KV pool rebalancing. Called at
    executor start-up, before the model loads and before anything allocates or waits for memory.

    Raises:
        ValueError: Naming every conflicting knob.
    """
    if not tier_requested(env):
        return
    conflicts = [
        f"{name}={env.get(name, '').strip()!r} (remote host tier)"
        for name in (remote_host_tier.TIER_ENV, remote_host_tier.LEND_GIB_ENV)
        if _is_set(env, name)
    ]
    if getattr(llm_args, "kv_connector_config", None) is not None:
        conflicts.append("kv_connector_config")
    kv_cache_config = getattr(llm_args, "kv_cache_config", None)
    if getattr(kv_cache_config, "enable_kv_pool_rebalance", False):
        conflicts.append("kv_cache_config.enable_kv_pool_rebalance")
    if conflicts:
        raise ValueError(
            f"{LOG_PREFIX} {TIER_ENV}={TIER_VALUE} cannot be enabled together with "
            f"{', '.join(conflicts)}: unset {TIER_ENV} or drop them"
        )


@dataclass(frozen=True)
class StorePlan:
    """What the KV cache manager needs to add the store level, decided before it is built."""

    tier_config: Any  # DiskCacheTierConfig(quota, path="", store=StoreTierConfig(...))
    quota_bytes: int
    reserve_bytes: int
    key_stem: str
    numa_node: Optional[int]
    preferred_segment: Optional[str]
    store_config_path: str
    preallocate: bool
    put_threads: int = DEFAULT_PUT_THREADS
    get_threads: int = DEFAULT_GET_THREADS
    rows_per_call: int = DEFAULT_ROWS_PER_CALL
    staging_bytes: int = 0  # 0: KVCMv2's default staging ring
    retry_budget_s: float = DEFAULT_RETRY_BUDGET_S
    fault_mode: str = FAULT_ABORT
    breaker_s: float = DEFAULT_BREAKER_S
    # Striping (TLLM_KV_STORE_TIER_STRIPE): the rank's segments, their weights (the providers' bytes)
    # and the rank's quota split over them; empty without striping (then preferred_segment applies).
    stripe_segments: tuple[str, ...] = ()
    stripe_weights: tuple[int, ...] = ()
    stripe_bytes: tuple[int, ...] = ()


def _number(name: str, text: str, *, positive: bool, unit: str = "") -> float:
    try:
        value = float(text)
    except ValueError as error:
        raise ValueError(f"{LOG_PREFIX} {name}={text!r} is not a number{unit}") from error
    if not value == value or value < 0 or (positive and value == 0):  # NaN, negative or zero
        raise ValueError(
            f"{LOG_PREFIX} {name}={text!r} must be {'positive' if positive else '>= 0'}"
        )
    return value


def _gib(name: str, text: str, *, positive: bool) -> int:
    return int(_number(name, text, positive=positive, unit=" of GiB") * _GIB)


def planned_quota_bytes(env: Mapping[str, str] = os.environ) -> int:
    """The store level's bytes per rank as ``plan_tier`` will plan them (``TLLM_KV_STORE_TIER_GIB``
    in whole granules), for sizing that runs before the plan (the pipeline stage host balance).

    0 when the tier is off, and when the tier or its quota knob does not parse: ``plan_tier`` then
    raises on every rank.
    """
    try:
        if not tier_requested(env):
            return 0
        text = env.get(GIB_ENV, "").strip()
        if not text:
            return 0
        return _gib(GIB_ENV, text, positive=True) // QUOTA_GRANULARITY * QUOTA_GRANULARITY
    except ValueError:
        return 0


def _count(env: Mapping[str, str], name: str, default: int, most: int) -> int:
    text = env.get(name, "").strip()
    if not text:
        return default
    try:
        value = int(text)
    except ValueError as error:
        raise ValueError(f"{LOG_PREFIX} {name}={text!r} is not an integer") from error
    if not 1 <= value <= most:
        raise ValueError(f"{LOG_PREFIX} {name}={text!r} must be between 1 and {most}")
    return value


def _staging_bytes(env: Mapping[str, str]) -> int:
    text = env.get(STAGING_GIB_ENV, "").strip()
    if not text:
        return 0
    staging = _gib(STAGING_GIB_ENV, text, positive=True) // QUOTA_GRANULARITY * QUOTA_GRANULARITY
    if staging == 0:
        raise ValueError(f"{LOG_PREFIX} {STAGING_GIB_ENV}={text!r} is less than 2 MiB")
    if staging > MAX_STAGING_BYTES:
        raise ValueError(
            f"{LOG_PREFIX} {STAGING_GIB_ENV}={text!r} exceeds {MAX_STAGING_BYTES // _GIB} GiB"
        )
    return staging


def _seconds(env: Mapping[str, str], name: str, default: float) -> float:
    text = env.get(name, "").strip()
    if not text:
        return default
    seconds = _number(name, text, positive=False, unit=" of seconds")
    if seconds == float("inf"):
        raise ValueError(f"{LOG_PREFIX} {name}={text!r} must be finite")
    return seconds


def _fault_mode(env: Mapping[str, str]) -> str:
    text = env.get(FAULT_MODE_ENV, "").strip()
    if not text:
        return FAULT_ABORT
    if text not in FAULT_MODES:
        raise ValueError(
            f"{LOG_PREFIX} {FAULT_MODE_ENV}={text!r} must be one of {', '.join(FAULT_MODES)}"
        )
    return text


def _flag(env: Mapping[str, str], name: str, default: bool) -> bool:
    text = env.get(name, "").strip()
    if not text:
        return default
    if text not in ("0", "1"):
        raise ValueError(f"{LOG_PREFIX} {name}={text!r} must be 0 or 1")
    return text == "1"


def _name_part(text: str) -> str:
    return _NAME_PART.sub("-", text) or "-"


def _job_name(env: Mapping[str, str]) -> str:
    return _name_part(env.get(JOB_ENV, "").strip() or "local")


def _process_name(env: Mapping[str, str]) -> str:
    """``<job>.<host>.<pid>``: names this process (and, on rank 0, its server) within the job."""
    host = _name_part(socket.gethostname().split(".")[0])
    return f"{_job_name(env)}.{host}.{os.getpid()}"


def key_stem(key_prefix: str, rank: int, env: Mapping[str, str] = os.environ) -> str:
    """``<key_prefix>/kvl/v1/<job>.<host>.<pid>/r<rank>``: unique per process without any collective,
    so a restarted server never meets its predecessor's objects and servers can share providers."""
    return f"{key_prefix}/kvl/v{KEY_FORMAT_VERSION}/{_process_name(env)}/r{rank}"


def _make_tier_config(quota_bytes: int, staging_bytes: int) -> Any:
    from tensorrt_llm.runtime.kv_cache_manager_v2 import DiskCacheTierConfig, StoreTierConfig

    return DiskCacheTierConfig(
        quota=quota_bytes,
        path="",
        store=StoreTierConfig(label=LABEL, staging_bytes=staging_bytes),
    )


def _gpu_numa_node() -> Optional[int]:
    """The NUMA node of this process's CUDA device, from sysfs; None where unknown."""
    import torch

    from ...disaggregation.blob.mooncake_setup import gpu_numa_node

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    # The sysfs address, as torch.numa formats it.
    pci_id = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
    return gpu_numa_node(pci_id)


def _allgather(mapping: Any, item: Any) -> list:
    if mapping.world_size <= 1:
        return [item]
    from ...distributed.communicator import Distributed

    return list(Distributed.get(mapping).allgather(item))


def _wait_for_providers(
    paths: list[str],
    wait_s: float,
    clock: Optional[Callable[[], float]] = None,
    sleep: Optional[Callable[[float], None]] = None,
) -> list[Any]:
    """The providers' ready records, in ``paths`` order, once every file exists."""
    from ...disaggregation.blob.mooncake_setup import read_provider_ready_file

    clock, sleep = clock or time.monotonic, sleep or time.sleep
    deadline = clock() + wait_s
    while True:
        records = [read_provider_ready_file(path) for path in paths]
        missing = [path for path, record in zip(paths, records) if record is None]
        if not missing:
            return records
        if clock() >= deadline:
            raise TimeoutError(
                f"{LOG_PREFIX} provider ready files missing after {wait_s:g} s "
                f"({WAIT_S_ENV}): {', '.join(missing)}"
            )
        sleep(_POLL_S)


@dataclass(frozen=True)
class _StripeClaims:
    """Where and for how many servers the cross-server capacity check of a striped tier runs."""

    servers: int
    claims_dir: str
    wait_s: float


@dataclass(frozen=True)
class _LocalPlan:
    plan: StorePlan
    segment_bytes: dict[str, int]  # by segment name, every provider
    slack: float
    # What this rank joins the allgather with: (preferred segment or None, quota), or with striping
    # a list of (segment, bytes) that sums to the quota.
    ask: Any = None
    claims: Optional[_StripeClaims] = None


def _split_quota(quota_bytes: int, weights: tuple[int, ...]) -> tuple[int, ...]:
    """``quota_bytes`` split in proportion to ``weights``, in whole bytes that sum to it (largest
    remainder, the lowest index first on a tie)."""
    total = sum(weights)
    parts = [quota_bytes * weight // total for weight in weights]
    order = sorted(range(len(weights)), key=lambda i: (-(quota_bytes * weights[i] % total), i))
    for i in order[: quota_bytes - sum(parts)]:
        parts[i] += 1
    return tuple(parts)


def _stripe_groups(text: str) -> list[list[str]]:
    """``TLLM_KV_STORE_TIER_PROVIDERS`` under striping: per NUMA node (``,``), its stripe's ready
    files (``|``)."""
    groups = [[path.strip() for path in group.split(STRIPE_SEPARATOR)] for group in text.split(",")]
    if not groups or not all(all(group) for group in groups):
        raise ValueError(
            f"{LOG_PREFIX} {PROVIDERS_ENV}={text!r} with {STRIPE_ENV}=1 must list, per NUMA node and "
            f"comma-separated, the ready files of that node's stripe, {STRIPE_SEPARATOR!r}-separated"
        )
    return groups


def _stripe_segment_bytes(records: Mapping[str, Any]) -> dict[str, int]:
    """Each provider's bytes by segment name, counted once however often its ready file is listed.

    Raises:
        ValueError: Two ready files name one segment with different bytes.
    """
    segment_bytes: dict[str, int] = {}
    for path, record in records.items():
        known = segment_bytes.setdefault(record.segment_name, record.segment_bytes)
        if known != record.segment_bytes:
            raise ValueError(
                f"{LOG_PREFIX} ready file {path} gives segment {record.segment_name} "
                f"{record.segment_bytes} bytes, another ready file {known}"
            )
    return segment_bytes


def _stripe_of_rank(
    groups: list[list[str]],
    records: Mapping[str, Any],
    segment_bytes: Mapping[str, int],
    numa_node: Optional[int],
    rank: int,
    env: Mapping[str, str],
) -> tuple[str, ...]:
    """The segments this rank stripes over: the ``TLLM_KV_STORE_TIER_SEGMENT`` override, else the
    stripe of its NUMA node, else the only stripe listed.

    Raises:
        ValueError: An override naming no provider, no stripe for the NUMA node among several, a
            segment listed twice in one stripe, or more than ``MAX_STRIPE_SEGMENTS`` segments.
    """
    override = env.get(SEGMENT_ENV, "").strip()
    if override:
        names = [name.strip() for name in override.split(STRIPE_SEPARATOR)]
        unknown = [name for name in names if name not in segment_bytes]
        if unknown:
            raise ValueError(
                f"{LOG_PREFIX} {SEGMENT_ENV}={override!r}: {unknown} are none of the providers' "
                f"segments {sorted(segment_bytes)}"
            )
    elif numa_node is not None and numa_node < len(groups):
        names = [records[path].segment_name for path in groups[numa_node]]
    elif len(groups) == 1:
        names = [records[path].segment_name for path in groups[0]]
    else:
        raise ValueError(
            f"{LOG_PREFIX} rank={rank}: no stripe for NUMA node {numa_node} among {len(groups)} "
            f"({PROVIDERS_ENV} lists one per NUMA node, in node order); set {SEGMENT_ENV} or fix "
            "the list"
        )
    if len(set(names)) != len(names):
        raise ValueError(f"{LOG_PREFIX} rank={rank}: the stripe {names} names a segment twice")
    if len(names) > MAX_STRIPE_SEGMENTS:
        raise ValueError(
            f"{LOG_PREFIX} rank={rank}: a stripe of {len(names)} segments exceeds "
            f"{MAX_STRIPE_SEGMENTS}"
        )
    return tuple(names)


def _plan_locally(
    *,
    mapping: Any,
    local_host_quota: int,
    codec_configured: bool,
    has_disk_tier: bool,
    has_remote_host_tier: bool,
    env: Mapping[str, str],
) -> _LocalPlan:
    from ...disaggregation.blob.mooncake_setup import load_store_config, preferred_segment_of_gpu

    if codec_configured:
        raise ValueError(
            f"{LOG_PREFIX} {TIER_ENV}={TIER_VALUE} cannot be combined with a cold-page codec"
        )
    if local_host_quota <= 0:
        raise ValueError(
            f"{LOG_PREFIX} {TIER_ENV}={TIER_VALUE} needs a local host tier (host_cache_size > 0)"
        )
    if has_disk_tier:
        raise ValueError(
            f"{LOG_PREFIX} {TIER_ENV}={TIER_VALUE} cannot be combined with a disk tier"
        )
    if has_remote_host_tier:
        raise ValueError(
            f"{LOG_PREFIX} {TIER_ENV}={TIER_VALUE} and the remote host tier are mutually exclusive"
        )
    config_path = env.get(CONFIG_ENV, "").strip()
    if not config_path:
        raise ValueError(
            f"{LOG_PREFIX} {TIER_ENV}={TIER_VALUE} needs {CONFIG_ENV} (the store config)"
        )
    blob, mooncake = load_store_config(config_path)
    if mooncake.protocol == "tcp" and not _flag(env, ALLOW_TCP_ENV, False):
        raise ValueError(
            f"{LOG_PREFIX} store config {config_path}: protocol tcp is for tests only "
            f"({ALLOW_TCP_ENV}=1 admits it)"
        )
    if mooncake.global_segment_size != 0:
        # A segment here would pin host memory on this node and join the master's placement pool.
        raise ValueError(
            f"{LOG_PREFIX} store config {config_path}: global_segment_size must be 0 on the store "
            "tier's ranks; the providers hold the objects"
        )
    if mooncake.local_buffer_size > MAX_LOCAL_BUFFER_BYTES:
        raise ValueError(
            f"{LOG_PREFIX} store config {config_path}: local_buffer_size "
            f"{mooncake.local_buffer_size} exceeds {MAX_LOCAL_BUFFER_BYTES}; the store tier's "
            "calls are zero copy and need none"
        )
    if env.get("GLOG_v", "").strip() not in ("", "0"):
        logger.warning(
            f"{LOG_PREFIX} GLOG_v={env.get('GLOG_v', '').strip()}: the Mooncake client then logs "
            "every key of every store call; run the store tier with GLOG_v=0"
        )
    stripe = _flag(env, STRIPE_ENV, False)
    providers = [path.strip() for path in env.get(PROVIDERS_ENV, "").split(",")]
    if stripe:
        groups = _stripe_groups(env.get(PROVIDERS_ENV, ""))
        servers = _count(env, STRIPE_SERVERS_ENV, 1, MAX_STRIPE_SERVERS)
    elif not any(providers) or not all(providers):
        raise ValueError(
            f"{LOG_PREFIX} {PROVIDERS_ENV}={env.get(PROVIDERS_ENV, '')!r} must list the providers' "
            "ready files, comma-separated, one per NUMA node"
        )
    else:
        # A striping knob without the stripe itself would leave the check to this server's ranks.
        stray = [
            name
            for name in (STRIPE_SERVERS_ENV, STRIPE_CLAIMS_DIR_ENV)
            if env.get(name, "").strip()
        ]
        if stray:
            raise ValueError(
                f"{LOG_PREFIX} {', '.join(stray)} apply only with {STRIPE_ENV}=1, which is not set"
            )
    gib_text = env.get(GIB_ENV, "").strip()
    if not gib_text:
        raise ValueError(
            f"{LOG_PREFIX} {TIER_ENV}={TIER_VALUE} needs {GIB_ENV} (store GiB per rank)"
        )
    quota_bytes = _gib(GIB_ENV, gib_text, positive=True) // QUOTA_GRANULARITY * QUOTA_GRANULARITY
    if quota_bytes == 0:
        raise ValueError(f"{LOG_PREFIX} {GIB_ENV}={gib_text!r} is less than 2 MiB")
    reserve_text = env.get(RESERVE_GIB_ENV, "").strip()
    reserve_bytes = (
        _gib(RESERVE_GIB_ENV, reserve_text, positive=False)
        if reserve_text
        else int(DEFAULT_RESERVE_GIB * _GIB)
    )
    wait_text = env.get(WAIT_S_ENV, "").strip()
    wait_s = _number(WAIT_S_ENV, wait_text, positive=True) if wait_text else DEFAULT_WAIT_S
    slack_text = env.get(SLACK_ENV, "").strip()
    slack = _number(SLACK_ENV, slack_text, positive=False) if slack_text else DEFAULT_SLACK
    preallocate = _flag(env, PREALLOCATE_ENV, True)
    put_threads = _count(env, PUT_THREADS_ENV, DEFAULT_PUT_THREADS, MAX_IO_THREADS)
    get_threads = _count(env, GET_THREADS_ENV, DEFAULT_GET_THREADS, MAX_IO_THREADS)
    rows_per_call = _count(env, ROWS_PER_CALL_ENV, DEFAULT_ROWS_PER_CALL, MAX_ROWS_PER_CALL)
    staging_bytes = _staging_bytes(env)
    retry_budget_s = _seconds(env, RETRY_BUDGET_S_ENV, DEFAULT_RETRY_BUDGET_S)
    fault_mode = _fault_mode(env)
    breaker_s = _seconds(env, BREAKER_S_ENV, DEFAULT_BREAKER_S)
    if fault_mode != FAULT_DEGRADE and env.get(BREAKER_S_ENV, "").strip():
        logger.warning(
            f"{LOG_PREFIX} {BREAKER_S_ENV} has no effect without {FAULT_MODE_ENV}={FAULT_DEGRADE}"
        )

    if stripe:
        return _plan_stripe_locally(
            mapping=mapping,
            groups=groups,
            servers=servers,
            blob_key_prefix=blob.key_prefix,
            config_path=config_path,
            quota_bytes=quota_bytes,
            reserve_bytes=reserve_bytes,
            wait_s=wait_s,
            slack=slack,
            preallocate=preallocate,
            put_threads=put_threads,
            get_threads=get_threads,
            rows_per_call=rows_per_call,
            staging_bytes=staging_bytes,
            retry_budget_s=retry_budget_s,
            fault_mode=fault_mode,
            breaker_s=breaker_s,
            env=env,
        )
    start = time.monotonic()
    records = _wait_for_providers(providers, wait_s)
    names = [record.segment_name for record in records]
    numa_node = _gpu_numa_node()
    override = env.get(SEGMENT_ENV, "").strip()
    if override:
        if override not in names:
            raise ValueError(
                f"{LOG_PREFIX} {SEGMENT_ENV}={override!r} is none of the providers' segments "
                f"{names}"
            )
        preferred = override
    else:
        chosen = preferred_segment_of_gpu(names, numa_node)
        preferred = chosen[0] if chosen else None
    if preferred is None:
        if len(set(names)) > 1:
            # The master would place this rank's objects on any segment, across sockets and planes.
            raise ValueError(
                f"{LOG_PREFIX} rank={mapping.rank}: no provider for NUMA node {numa_node} among "
                f"{len(names)} ({PROVIDERS_ENV} lists one per NUMA node, in node order); set "
                f"{SEGMENT_ENV} or fix the list"
            )
        logger.warning(
            f"{LOG_PREFIX} rank={mapping.rank}: no provider for NUMA node {numa_node} among "
            f"{len(names)} ({PROVIDERS_ENV}); the master places this rank's objects"
        )
    segment_bytes: dict[str, int] = {}
    for record in records:
        segment_bytes[record.segment_name] = (
            segment_bytes.get(record.segment_name, 0) + record.segment_bytes
        )
    plan = StorePlan(
        tier_config=_make_tier_config(quota_bytes, staging_bytes),
        quota_bytes=quota_bytes,
        reserve_bytes=reserve_bytes,
        key_stem=key_stem(blob.key_prefix, mapping.rank, env),
        numa_node=numa_node,
        preferred_segment=preferred,
        store_config_path=config_path,
        preallocate=preallocate,
        put_threads=put_threads,
        get_threads=get_threads,
        rows_per_call=rows_per_call,
        staging_bytes=staging_bytes,
        retry_budget_s=retry_budget_s,
        fault_mode=fault_mode,
        breaker_s=breaker_s,
    )
    logger.info(
        f"{LOG_PREFIX} rank={mapping.rank}: planned quota={quota_bytes / _GIB:.2f} GiB "
        f"reserve={reserve_bytes / _GIB:.2f} GiB numa={numa_node} segment={preferred} "
        f"providers={len(records)} after {time.monotonic() - start:.1f} s wait"
    )
    _log_fault_mode(mapping.rank, plan)
    return _LocalPlan(plan, segment_bytes, slack, ask=(preferred, quota_bytes))


def _log_fault_mode(rank: int, plan: StorePlan) -> None:
    """Logs a ``degrade`` fault mode once per rank (the line the readout looks for)."""
    if plan.fault_mode == FAULT_DEGRADE:
        logger.info(
            f"{LOG_PREFIX} rank={rank}: fault mode {plan.fault_mode}: a failed store op loses "
            f"its pages instead of ending the process (breaker {plan.breaker_s:g} s, retry budget "
            f"{plan.retry_budget_s:g} s)"
        )


def _plan_stripe_locally(
    *,
    mapping: Any,
    groups: list[list[str]],
    servers: int,
    blob_key_prefix: str,
    config_path: str,
    quota_bytes: int,
    reserve_bytes: int,
    wait_s: float,
    slack: float,
    preallocate: bool,
    put_threads: int,
    get_threads: int,
    rows_per_call: int,
    staging_bytes: int,
    retry_budget_s: float,
    fault_mode: str,
    breaker_s: float,
    env: Mapping[str, str],
) -> _LocalPlan:
    """``_plan_locally`` under ``TLLM_KV_STORE_TIER_STRIPE=1``, once the shared knobs are parsed."""
    start = time.monotonic()
    paths = list(dict.fromkeys(path for group in groups for path in group))
    records = dict(zip(paths, _wait_for_providers(paths, wait_s)))
    segment_bytes = _stripe_segment_bytes(records)
    numa_node = _gpu_numa_node()
    segments = _stripe_of_rank(groups, records, segment_bytes, numa_node, mapping.rank, env)
    weights = tuple(segment_bytes[name] for name in segments)
    parts = _split_quota(quota_bytes, weights)
    claims_dir = env.get(STRIPE_CLAIMS_DIR_ENV, "").strip() or os.path.join(
        os.path.dirname(os.path.abspath(paths[0])), CLAIMS_DIR_NAME
    )
    plan = StorePlan(
        tier_config=_make_tier_config(quota_bytes, staging_bytes),
        quota_bytes=quota_bytes,
        reserve_bytes=reserve_bytes,
        key_stem=key_stem(blob_key_prefix, mapping.rank, env),
        numa_node=numa_node,
        preferred_segment=None,
        store_config_path=config_path,
        preallocate=preallocate,
        put_threads=put_threads,
        get_threads=get_threads,
        rows_per_call=rows_per_call,
        staging_bytes=staging_bytes,
        retry_budget_s=retry_budget_s,
        fault_mode=fault_mode,
        breaker_s=breaker_s,
        stripe_segments=segments,
        stripe_weights=weights,
        stripe_bytes=parts,
    )
    stripe_text = ",".join(f"{name}={part / _GIB:.2f}" for name, part in zip(segments, parts))
    logger.info(
        f"{LOG_PREFIX} rank={mapping.rank}: planned quota={quota_bytes / _GIB:.2f} GiB "
        f"reserve={reserve_bytes / _GIB:.2f} GiB numa={numa_node} stripe=({stripe_text}) GiB "
        f"servers={servers} providers={len(records)} after {time.monotonic() - start:.1f} s wait"
    )
    _log_fault_mode(mapping.rank, plan)
    claims = _StripeClaims(servers, claims_dir, wait_s) if servers > 1 else None
    return _LocalPlan(plan, segment_bytes, slack, ask=list(zip(segments, parts)), claims=claims)


def _asks_of(gathered: list) -> list[tuple[Optional[str], int]]:
    """The (segment or None, bytes) asks of every rank: a striped rank joins with a non-empty
    sequence of them, an unstriped rank with one. Told apart by shape rather than by container type,
    so that a transport turning tuples into lists cannot make one read as the other."""
    asks: list[tuple[Optional[str], int]] = []
    for entry in gathered:
        if entry and isinstance(entry[0], (list, tuple)):
            asks.extend(tuple(pair) for pair in entry)
        else:
            asks.append(tuple(entry))
    return asks


def _read_claim(path: str) -> dict[str, int]:
    """The asks per segment of one claim file.

    Raises:
        ValueError: The file is not a claim.
    """
    with open(path) as handle:
        try:
            record = json.load(handle)
        except json.JSONDecodeError as error:
            raise ValueError(f"{LOG_PREFIX} claim file {path} is not JSON: {error}") from error
    asks = record.get("asks") if isinstance(record, dict) else None
    if not isinstance(asks, dict) or not all(
        isinstance(name, str)
        and isinstance(nbytes, int)
        and not isinstance(nbytes, bool)
        and nbytes >= 0
        for name, nbytes in asks.items()
    ):
        raise ValueError(f"{LOG_PREFIX} claim file {path} has no asks of segment name to bytes")
    return asks


def _exchange_claims(
    *,
    write: bool,
    claims_dir: str,
    job: str,
    server: str,
    totals: Mapping[str, int],
    servers: int,
    wait_s: float,
    clock: Optional[Callable[[], float]] = None,
    sleep: Optional[Callable[[float], None]] = None,
) -> dict[str, dict[str, int]]:
    """With ``write``, publishes this server's asks per segment as ``<claims_dir>/<server>.json``
    (whole or not at all: a rename); then waits until the claims of at least ``servers`` servers of
    ``job`` exist and returns every one of them, by server. More claims than ``servers`` are all
    returned: a server that ended without a clean shutdown still holds its objects (a cleanly ended
    one's claim is counted too, which can only refuse, never admit, an overcommit). With stale
    claims, a server that checks early may see ``servers`` claims without a live one; the live
    server that publishes last always sees every claim, so an overcommit still fails there.

    Raises:
        TimeoutError: Fewer than ``servers`` claims after ``wait_s``.
        ValueError: A malformed claim file.
        OSError: The claim could not be written.
    """
    clock, sleep = clock or time.monotonic, sleep or time.sleep
    if write:
        os.makedirs(claims_dir, exist_ok=True)
        temporary = os.path.join(claims_dir, f".{server}.json.tmp")
        with open(temporary, "w") as handle:
            json.dump({"server": server, "asks": dict(totals)}, handle)
        os.replace(temporary, os.path.join(claims_dir, f"{server}.json"))
    deadline = clock() + wait_s
    while True:
        try:
            names = sorted(
                name
                for name in os.listdir(claims_dir)
                if name.startswith(f"{job}.") and name.endswith(".json")
            )
        except FileNotFoundError:
            names = []
        if len(names) >= servers:
            if len(names) > servers:
                logger.warning(
                    f"{LOG_PREFIX} {len(names)} claims in {claims_dir} for {servers} servers "
                    f"({STRIPE_SERVERS_ENV}); counting all of them"
                )
            return {
                name[: -len(".json")]: _read_claim(os.path.join(claims_dir, name)) for name in names
            }
        if clock() >= deadline:
            raise TimeoutError(
                f"{LOG_PREFIX} {len(names)} of {servers} servers' claims in {claims_dir} after "
                f"{wait_s:g} s ({STRIPE_SERVERS_ENV}, {WAIT_S_ENV})"
            )
        sleep(_POLL_S)


def _check_claims(mapping: Any, local: _LocalPlan, asks: list, env: Mapping[str, str]) -> None:
    """The cross-server capacity check of a striped tier; every planning rank joins its verdict.

    Raises:
        ValueError, TimeoutError, OSError: Here (the check itself).
        RuntimeError: The check failed on another rank.
    """
    claims = local.claims
    error: Optional[Exception] = None
    try:
        totals: dict[str, int] = {}
        for segment, nbytes in asks:
            totals[segment] = totals.get(segment, 0) + nbytes
        everyone = _exchange_claims(
            write=mapping.rank == 0,
            claims_dir=claims.claims_dir,
            job=_job_name(env),
            server=_process_name(env),
            totals=totals,
            servers=claims.servers,
            wait_s=claims.wait_s,
        )
        check_capacity(
            [(segment, nbytes) for claim in everyone.values() for segment, nbytes in claim.items()],
            local.segment_bytes,
            local.slack,
        )
        logger.info(
            f"{LOG_PREFIX} rank={mapping.rank}: the asks of {len(everyone)} servers fit the providers"
        )
    except Exception as exc:  # re-raised after the verdict allgather every planning rank joins
        error = exc
    verdicts = _allgather(mapping, None if error is None else repr(error))
    if error is not None:
        raise error
    failed = [verdict for verdict in verdicts if verdict is not None]
    if failed:
        raise RuntimeError(
            f"{LOG_PREFIX} the cross-server capacity check failed on another rank: {failed[0]}"
        )


def check_capacity(
    asks: list[tuple[Optional[str], int]], segment_bytes: dict[str, int], slack: float
) -> None:
    """Refuses an overcommit: the quotas of the ranks preferring a segment, times ``1 + slack`` (the
    provider allocator's overhead), must fit the segment, and all quotas all segments. ``asks``
    holds (preferred segment or None, quota) of every rank.

    Raises:
        ValueError: Naming the overcommitted segment, or the total.
    """
    by_segment: dict[str, int] = {}
    for segment, quota in asks:
        if segment is not None:
            by_segment[segment] = by_segment.get(segment, 0) + quota
    for segment, wanted in sorted(by_segment.items()):
        have = segment_bytes.get(segment)
        if have is None:
            raise ValueError(
                f"{LOG_PREFIX} segment {segment} is preferred but no provider lists it"
            )
        if wanted * (1 + slack) > have:
            raise ValueError(
                f"{LOG_PREFIX} the ranks preferring segment {segment} ask {wanted / _GIB:.2f} GiB, "
                f"which with {SLACK_ENV}={slack:g} exceeds its {have / _GIB:.2f} GiB; lower "
                f"{GIB_ENV} or give the provider more memory"
            )
    wanted, have = sum(quota for _, quota in asks), sum(segment_bytes.values())
    if wanted * (1 + slack) > have:
        raise ValueError(
            f"{LOG_PREFIX} the ranks ask {wanted / _GIB:.2f} GiB in all, which with "
            f"{SLACK_ENV}={slack:g} exceeds the providers' {have / _GIB:.2f} GiB"
        )


def plan_tier(
    *,
    mapping: Any,
    is_draft: bool,
    is_estimating: bool,
    local_host_quota: int,
    codec_configured: bool,
    has_disk_tier: bool,
    has_remote_host_tier: bool,
    env: Mapping[str, str] = os.environ,
) -> Optional[StorePlan]:
    """The store level to append to the tier list, or None when the tier is off or not for this
    manager (the draft and the estimation managers keep their local tiers).

    Every rank planning a store level joins one allgather of (preferred segment, quota), or with
    striping of its (segment, bytes) parts, also when its local planning failed, so that no rank
    waits for another that raised; the capacity check then runs over all ranks. Without striping,
    other servers sharing the providers are not seen: their recipes must size the providers for all,
    and preallocation fails at bring-up on an overcommit anyway. With striping and
    ``TLLM_KV_STORE_TIER_STRIPE_SERVERS`` above 1, the servers' claim files extend the check to all
    of them, and every rank joins a second allgather of its verdict.

    Raises:
        ValueError: A conflicting tier or codec, a missing host tier, a bad knob or store config,
            or an overcommitted provider.
        TimeoutError: A provider ready file did not appear within ``TLLM_KV_STORE_TIER_WAIT_S``.
        RuntimeError: Planning failed on another rank.
    """
    if not tier_requested(env):
        return None
    if is_draft or is_estimating:
        logger.info(
            f"{LOG_PREFIX} rank={mapping.rank}: no store tier on the "
            f"{'draft' if is_draft else 'estimation'} KV cache manager"
        )
        return None
    local: Optional[_LocalPlan] = None
    error: Optional[Exception] = None
    try:
        local = _plan_locally(
            mapping=mapping,
            local_host_quota=local_host_quota,
            codec_configured=codec_configured,
            has_disk_tier=has_disk_tier,
            has_remote_host_tier=has_remote_host_tier,
            env=env,
        )
    except Exception as exc:  # re-raised after the allgather every planning rank joins
        error = exc
    mine = None if local is None else local.ask
    gathered = _allgather(mapping, mine)
    if error is not None:
        raise error
    if any(entry is None for entry in gathered):
        raise RuntimeError(f"{LOG_PREFIX} planning the store tier failed on another rank")
    asks = _asks_of(gathered)
    check_capacity(asks, local.segment_bytes, local.slack)
    if local.claims is not None:
        _check_claims(mapping, local, asks, env)
    return local.plan


def select_store_prefetch(
    requests: Any,
    kv_cache_map: Mapping[int, Any],
    prefetched: dict,
    limit: int,
    reserved_depth: Callable[[Any], Optional[int]],
) -> tuple[list, list]:
    """The waiting first context chunks whose store-tier pages to move to the host tier now, at most
    ``limit`` in ``requests`` order.

    A request without a KV cache is prefetched through a transient cache, once. A request whose
    stage-agreement reservation (``reserved_depth`` not None) holds a cache in ``kv_cache_map`` is
    prefetched through that cache, once per cache: a reservation made again is prefetched again.
    ``prefetched`` maps a request id to the cache it was prefetched through (None: a transient
    one); it is updated, and the caller drops a request's entry when the request ends.

    Returns:
        (requests to prefetch through a transient cache, (request, cache) of held reservations).
    """
    fresh: list = []
    held: list = []
    for req in requests:
        if len(fresh) + len(held) >= limit:
            break
        if not req.is_first_context_chunk:
            continue
        request_id = req.py_request_id
        cache = kv_cache_map.get(request_id)
        if cache is None:
            if request_id not in prefetched:
                prefetched[request_id] = None
                fresh.append(req)
        elif reserved_depth(req) is not None and prefetched.get(request_id) is not cache:
            prefetched[request_id] = cache
            held.append((req, cache))
    return fresh, held


def _require_store_worker() -> Any:
    from ...disaggregation.blob.mooncake_setup import STORE_WORKER_API_VERSION

    try:
        import tensorrt_llm.mooncake_store_worker as store_worker
    except ImportError as error:
        raise RuntimeError(
            f"{LOG_PREFIX} the Mooncake store worker is not built: {error}"
        ) from error
    api_version = getattr(store_worker, "API_VERSION", None)
    if api_version != STORE_WORKER_API_VERSION or not hasattr(store_worker, "StoreLevelIo"):
        raise RuntimeError(
            f"{LOG_PREFIX} the store worker module has API version {api_version}, this code needs "
            f"{STORE_WORKER_API_VERSION}: it was built from other sources"
        )
    return store_worker


def _open_sdk(store_config_path: str) -> Any:
    from ...disaggregation.blob.mooncake_setup import load_store_config, open_sdk

    _, mooncake = load_store_config(store_config_path)
    return open_sdk(mooncake)


def _release_after_failed_attach(store: Any, io: Any) -> None:
    """Best-effort cleanup of a bring-up that failed: the error that ended it is what is raised."""
    steps = [] if io is None else [io.remove_all, lambda: io.close(0.0)]
    for step in steps + [store.close]:
        try:
            step()
        except Exception as error:  # the bring-up's own error is the one raised
            logger.warning(f"{LOG_PREFIX} cleanup after a failed attach: {error!r}")


class StoreTierRuntime:
    """The store level of one KV cache manager: the Mooncake client, its IO table attached to KVCMv2,
    the periodic stats line, and the cleanup at shutdown."""

    def __init__(self, plan: StorePlan, impl: Any, mapping: Any, store: Any, io: Any) -> None:
        self.plan = plan
        self.rank = mapping.rank
        self._impl = impl
        self._store = store
        self._io = io
        self._closed = False
        self._last_log: Optional[float] = None
        self._last_bytes: tuple[int, int] = (0, 0)
        self._last_degrade_events = 0

    @classmethod
    def attach(cls, plan: StorePlan, impl: Any, mapping: Any) -> "StoreTierRuntime":
        """Opens the Mooncake client, builds the IO table and attaches it to ``impl`` (KVCMv2), which
        registers the host level and the staging ring, preallocates every slot object and
        self-tests. Call after the host level's mappings are final (after the THP collapse).

        Raises:
            RuntimeError: The store worker is missing or stale, or KVCMv2 refused the table.
            Whatever ``open_sdk`` raises.
        """
        store_worker = _require_store_worker()
        start = time.monotonic()
        store = _open_sdk(plan.store_config_path)
        io = None
        # Passed only when set away from the store worker's defaults.
        fault_options: dict[str, Any] = {}
        if plan.retry_budget_s != DEFAULT_RETRY_BUDGET_S:
            fault_options["retry_budget_s"] = plan.retry_budget_s
        if plan.fault_mode != FAULT_ABORT:
            fault_options["fatal_mode"] = plan.fault_mode
            fault_options["breaker_s"] = plan.breaker_s
        # Only a striped plan passes the stripe, so the unstriped call is unchanged.
        stripe_options = (
            {
                "stripe_segments": list(plan.stripe_segments),
                "stripe_weights": list(plan.stripe_weights),
            }
            if plan.stripe_segments
            else {}
        )
        try:
            io = store_worker.StoreLevelIo(
                store._get_pyclient_capsule(),
                plan.key_stem,
                [plan.preferred_segment] if plan.preferred_segment else [],
                preallocate=plan.preallocate,
                put_threads=plan.put_threads,
                get_threads=plan.get_threads,
                rows_per_call=plan.rows_per_call,
                **fault_options,
                **stripe_options,
            )
            open_s = time.monotonic() - start
            # The manager keeps `io` (which owns the table) alive for as long as it may call it.
            impl.attach_store_level_io(io.table_address(), io)
        except BaseException:
            _release_after_failed_attach(store, io)
            raise
        runtime = cls(plan, impl, mapping, store, io)
        if plan.fault_mode == FAULT_DEGRADE and not runtime._manager_degrades():
            # The IO completes failed ops; a manager that does not track them would reuse lost pages.
            runtime.abandon()
            raise RuntimeError(
                f"{LOG_PREFIX} rank={mapping.rank}: the IO runs {FAULT_MODE_ENV}={FAULT_DEGRADE} but "
                "the KV cache manager's store level does not (it reads the same variable at attach): "
                "a stale build, or the variable is not set in this process's environment"
            )
        stats = io.stats()
        slots = "/".join(str(count) for _, count in io.layout())
        staging = f"{plan.staging_bytes >> 20} MiB" if plan.staging_bytes else "default"
        segment = plan.preferred_segment
        if plan.stripe_segments:
            shares = "/".join(f"{name}={slots}" for name, slots, _ in io.stripe_layout())
            segment = f"stripe({shares})"
        logger.info(
            f"{LOG_PREFIX} rank={mapping.rank} numa={plan.numa_node} "
            f"segment={segment} quota={plan.quota_bytes / _GIB:.2f} GiB "
            f"slots={slots} open={open_s:.1f}s prealloc={stats['configure_us'] / 1e6:.1f}s "
            f"register={stats['register_us'] / 1e6:.1f}s "
            f"registered={stats['registered_bytes'] / _GIB:.2f} GiB "
            f"put_threads={plan.put_threads} get_threads={plan.get_threads} "
            f"rows_per_call={plan.rows_per_call} staging={staging} key_stem={plan.key_stem}"
        )
        return runtime

    def maybe_log(self, now: float, force: bool = False) -> None:
        """Logs one stats line every STATS_INTERVAL_S (``now`` from ``time.monotonic()``), or at once
        with ``force``. ``used`` counts the slots written at least once."""
        if self._last_log is None:
            self._last_log = now
            if not force:
                return
        if not force and now - self._last_log < STATS_INTERVAL_S:
            return
        try:
            level = self._impl.get_store_level_stats()
        except Exception as error:  # a manager already shut down; the IO's counters still answer
            logger.debug(f"{LOG_PREFIX} rank={self.rank}: no level stats: {error!r}")
            level = {}
        io = self._io.stats()
        elapsed = max(now - self._last_log, 1e-9)
        demoted, promoted = int(level.get("demoted_bytes", 0)), int(level.get("promoted_bytes", 0))
        demote_rate = (demoted - self._last_bytes[0]) / elapsed / _GIB
        promote_rate = (promoted - self._last_bytes[1]) / elapsed / _GIB
        self._last_log, self._last_bytes = now, (demoted, promoted)
        num_slots = sum(count for _, count in self._io.layout())
        logger.info(
            f"{LOG_PREFIX} rank={self.rank} used={io['slots_written']}/{num_slots} "
            f"demote={demote_rate:.2f} GiB/s promote={promote_rate:.2f} GiB/s "
            f"to_gpu={level.get('promoted_to_gpu_pages', 0)} "
            f"prefetched={level.get('prefetched_pages', 0)} "
            f"put p50/p99={io['put_p50_us']}/{io['put_p99_us']} us "
            f"get p50/p99={io['get_p50_us']}/{io['get_p99_us']} us "
            f"queued={io['queued_ops']} max_queued={io['max_queued_ops']} retries={io['retries']} "
            f"reallocated={io.get('put_rows_reallocated', 0)} "
            f"lease_expired={io.get('lease_expired_gets', 0)} "
            f"reserve={level.get('reserve_evicted_slots', 0)} "
            f"parked_streams={level.get('parked_streams', 0)}"
            + (self._degrade_fields(io, level) if self.plan.fault_mode == FAULT_DEGRADE else "")
        )

    def _manager_degrades(self) -> bool:
        try:
            return bool(int(self._impl.get_store_level_stats().get("fault_degrade", 0)))
        except Exception as error:  # a manager that cannot answer does not track failures
            logger.warning(f"{LOG_PREFIX} rank={self.rank}: no level stats: {error!r}")
            return False

    def _degrade_fields(self, io: Mapping[str, int], level: Mapping[str, int]) -> str:
        """The degrade counters of the stats line; also warns once per line when new events came."""
        events = int(io.get("degrade_events", 0))
        fields = (
            f" degrade_events={events} lost_slots={io.get('lost_slots', 0)} "
            f"put_rows_lost={io.get('degraded_put_rows', 0)} "
            f"get_rows_failed={io.get('degraded_get_rows', 0)} "
            f"lost_slot_gets={io.get('lost_slot_get_rows', 0)} "
            f"breaker_trips={io.get('breaker_trips', 0)} "
            f"breaker_skipped={io.get('breaker_skipped_rows', 0)} "
            f"failed_put_ops={level.get('failed_put_ops', 0)} "
            f"failed_get_ops={level.get('failed_get_ops', 0)} "
            f"unreadable_matches={level.get('unreadable_matches', 0)}"
        )
        if events > self._last_degrade_events:
            logger.warning(
                f"{LOG_PREFIX} rank={self.rank}: {events - self._last_degrade_events} new store "
                f"degrade event(s) ({events} in all); the run continues with those pages lost"
            )
            self._last_degrade_events = events
        return fields

    def abandon(self) -> None:
        """Undoes an attach the manager will not keep (its bring-up failed afterwards, here or on
        another rank): detaches the IO from the manager, then closes. Failures are logged, not
        raised: the bring-up's own error is the one that ends it."""
        try:
            self._impl.detach_store_level_io(CLOSE_TIMEOUT_S)
        except Exception as error:  # the bring-up's own error is the one raised
            logger.warning(
                f"{LOG_PREFIX} rank={self.rank}: detach after a failed bring-up: {error!r}"
            )
        try:
            self.close()
        except Exception as error:  # the bring-up's own error is the one raised
            logger.warning(
                f"{LOG_PREFIX} rank={self.rank}: close after a failed bring-up: {error!r}"
            )

    def _io_attached(self) -> bool:
        try:
            return bool(self._impl.get_store_level_stats().get("io_attached", 0))
        except Exception:  # a manager that cannot answer has no use for the IO
            return False

    def close(self) -> None:
        """After the KV cache manager shut down (its store level detached): logs the last stats,
        removes this process's objects, stops the IO threads and closes the client. Idempotent.
        Every step runs; the first failure is raised at the end. While the manager still has the
        IO attached (its shutdown failed), only the stats are logged: the manager may still call
        the IO, so the objects, the threads and the client stay."""
        if self._closed:
            return
        self._closed = True
        if self._io_attached():
            self.maybe_log(time.monotonic(), force=True)
            logger.error(
                f"{LOG_PREFIX} rank={self.rank}: the store IO is still attached to the KV cache "
                "manager; leaving its objects, threads and client to the process exit"
            )
            return
        failures: list[BaseException] = []
        steps = (
            ("stats", lambda: self.maybe_log(time.monotonic(), force=True)),
            ("remove", self._remove_all),
            ("io", lambda: self._io.close(CLOSE_TIMEOUT_S)),
            ("client", self._store.close),
        )
        for name, step in steps:
            try:
                step()
            except Exception as error:  # every step runs; the first failure is raised below
                logger.error(f"{LOG_PREFIX} rank={self.rank}: closing ({name}) failed: {error!r}")
                failures.append(error)
        if failures:
            raise failures[0]

    def _remove_all(self) -> None:
        removed = self._io.remove_all()
        if removed < 0:
            raise RuntimeError(f"{LOG_PREFIX} removing the store objects failed with {removed}")
        logger.info(f"{LOG_PREFIX} rank={self.rank}: removed {removed} store objects")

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
"""What the KVCMv2 store level relies on in Mooncake 0.3.13, on a real master and a provider
(``trtllm-serve mooncake_provider``) over TCP on this host, through the store level IO.

- Upserting a preallocated slot object (same key, same size) allocates nothing: the master's
  allocated bytes stay flat.
- A get grants a read lease but holds no reference, so an upsert of the key right after it is
  never refused as busy.
- Hard-pinned objects are never evicted, even with the store full and eviction on.
- ``remove_all`` removes every object under the key stem, read leases notwithstanding.
- Preallocation fails at bring-up when the provider has no room.

Skipped where ``mooncake_master``, the SDK (``mooncake.store``) or the store worker is missing.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import json
import os
import secrets
import shutil
import socket
import subprocess  # nosec B404
import time
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
from _torch.executor.kv_cache.store_level_fakes import DoneWords, HostBuffer


def _missing() -> str | None:
    if shutil.which("mooncake_master") is None:
        return "mooncake_master is not on PATH"
    try:
        if importlib.util.find_spec("mooncake.store") is None:
            return "mooncake.store does not import"
    except ImportError:
        return "mooncake.store does not import"
    try:
        worker = importlib.import_module("tensorrt_llm.mooncake_store_worker")
    except ImportError:
        return "the store worker (tensorrt_llm.mooncake_store_worker) is not built"
    if not hasattr(worker, "StoreLevelIo"):
        return "the store worker has no StoreLevelIo"
    return None


_SKIP_REASON = _missing()
pytestmark = pytest.mark.skipif(_SKIP_REASON is not None, reason=str(_SKIP_REASON))

PROTOCOL = "tcp"
WAIT_S = 60.0
PROVIDER_BYTES = 64 << 20
SLOT_BYTES = 64 << 10
NUM_SLOTS = 256  # 16 MiB of the provider's 64
ROWS_PER_OP = 64
UPSERTS = 10_000
MASTER_ATTEMPTS = 3
PUT, GET = 1, 2
# The recipe's master: the eviction thread never evicts, the lease TTL is the default.
RECIPE_FLAGS = (
    "--eviction_high_watermark_ratio=1.0",
    "--eviction_ratio=0.0",
    "--default_kv_lease_ttl=10000",
    "--enable_offload=false",
)
# A master that evicts above half full, to show that hard-pinned objects are never candidates.
EVICTING_FLAGS = (
    "--eviction_high_watermark_ratio=0.5",
    "--eviction_ratio=0.05",
    "--default_kv_lease_ttl=1000",
    "--enable_offload=false",
)
# The master's eviction thread looks every 10 ms; a margin for the RPCs around it.
EVICTION_SETTLE_S = 5.0


@dataclass(frozen=True)
class Master:
    address: str  # host:rpc_port
    metrics_url: str  # http://host:metrics_port

    def metrics(self) -> dict[str, float]:
        with urllib.request.urlopen(f"{self.metrics_url}/metrics", timeout=10) as reply:
            lines = reply.read().decode().splitlines()
        return {
            name: float(value)
            for name, value in (line.rsplit(" ", 1) for line in lines if line and line[0] != "#")
        }


@contextlib.contextmanager
def running_master(run_dir: Path, flags: tuple[str, ...]) -> Iterator[Master]:
    """A ``mooncake_master`` on free ports with ``flags`` and ``GLOG_v=0``, for the body's duration."""
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.config import local_address
    from tensorrt_llm._utils import get_free_ports

    host = local_address()
    run_dir.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, MASTER_ATTEMPTS + 1):
        rpc_port, metrics_port = get_free_ports(2)
        command = [shutil.which("mooncake_master"), f"--rpc_port={rpc_port}"]
        command += [f"--metrics_port={metrics_port}", "--enable_metric_reporting=true", *flags]
        with open(run_dir / f"master-{attempt}.log", "wb") as log:
            process = subprocess.Popen(  # nosec B603
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, GLOG_logtostderr="1", GLOG_v="0"),
            )
        try:
            if _accepts(host, rpc_port, process):
                yield Master(f"{host}:{rpc_port}", f"http://{host}:{metrics_port}")
                return
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    raise RuntimeError(f"mooncake_master did not start; see {run_dir}")


def _accepts(host: str, port: int, process: subprocess.Popen) -> bool:
    deadline = time.monotonic() + WAIT_S
    while time.monotonic() < deadline and process.poll() is None:
        with contextlib.suppress(OSError):
            socket.create_connection((host, port), timeout=1).close()
            return True
        time.sleep(0.1)
    return False


@contextlib.contextmanager
def running_pool(run_dir: Path, flags: tuple[str, ...]) -> Iterator[tuple[Master, str]]:
    """A master with ``flags`` and one provider of PROVIDER_BYTES; yields the master and the
    provider's segment name."""
    from test_common.mooncake_utils import running_segment_provider

    with contextlib.ExitStack() as stack:
        master = stack.enter_context(running_master(run_dir, flags))
        provider_dir = run_dir / "provider"
        stack.enter_context(
            running_segment_provider(
                master.address, str(provider_dir), segment_size=PROVIDER_BYTES, protocol=PROTOCOL
            )
        )
        ready = json.loads((provider_dir / "segment_provider.ready").read_text())
        yield master, ready["segment_name"]


class Level:
    """A store level IO over a real client: NUM_SLOTS slots of SLOT_BYTES in one pool group, and a
    registered host region of NUM_SLOTS slots."""

    def __init__(self, master: Master, segment: str, num_slots: int = NUM_SLOTS) -> None:
        from tensorrt_llm import mooncake_store_worker
        from tensorrt_llm._torch.disaggregation.blob.mooncake_setup import MooncakeConfig, open_sdk

        self.store = open_sdk(MooncakeConfig(master.address, protocol=PROTOCOL))
        self.stem = f"store-level-real/{secrets.token_hex(4)}/r0"
        self.io = mooncake_store_worker.StoreLevelIo(
            self.store._get_pyclient_capsule(), self.stem, [segment], fatal_mode="record"
        )
        self.num_slots = num_slots
        self.host = HostBuffer(NUM_SLOTS * SLOT_BYTES)
        assert self.io._test_register(self.host.address, self.host.nbytes) == 0
        self.words = DoneWords(1)
        self.seq = 0

    def configure(self) -> int:
        return self.io._test_configure([SLOT_BYTES], [self.num_slots])

    def run(self, kind: int, slots: list[int]) -> None:
        """One op over ``slots`` (host slot i holds store slot i), waited for."""
        self.seq += 1
        rows = [(0, slot, self.host.address + (slot % NUM_SLOTS) * SLOT_BYTES) for slot in slots]
        self.io._test_submit(kind, rows, self.words.address(0), self.seq, self.seq)
        assert self.words.wait(0, self.seq, WAIT_S), self.io.fatal_records()

    def close(self) -> None:
        self.io.remove_all()
        self.io.close(WAIT_S)
        assert self.io._test_unregister(self.host.address) == 0
        self.store.close()


def test_upserts_of_preallocated_slots_allocate_nothing(tmp_path: Path) -> None:
    with running_pool(tmp_path, RECIPE_FLAGS) as (master, segment):
        level = Level(master, segment)
        assert level.configure() == 0
        allocated = master.metrics()["master_allocated_bytes"]
        assert allocated >= NUM_SLOTS * SLOT_BYTES
        for first in range(0, UPSERTS, ROWS_PER_OP):
            count = min(ROWS_PER_OP, UPSERTS - first)
            level.run(PUT, [(first + i) % NUM_SLOTS for i in range(count)])
        metrics = master.metrics()
        assert metrics["master_allocated_bytes"] == allocated
        assert metrics["master_key_count"] == NUM_SLOTS
        assert level.io.stats()["retries"] == 0 and level.io.fatal_records() == []
        level.close()


def test_an_upsert_right_after_a_get_is_never_busy(tmp_path: Path) -> None:
    with running_pool(tmp_path, RECIPE_FLAGS) as (master, segment):
        level = Level(master, segment)
        assert level.configure() == 0
        for first in range(0, UPSERTS, ROWS_PER_OP):
            slots = [(first + i) % NUM_SLOTS for i in range(ROWS_PER_OP)]
            level.run(GET, slots)
            level.run(PUT, slots)
        stats = level.io.stats()
        assert stats["retries"] == 0 and level.io.fatal_records() == []
        assert stats["get_rows"] >= UPSERTS and stats["put_rows"] >= UPSERTS
        level.close()


def test_a_full_store_of_hard_pinned_objects_evicts_nothing(tmp_path: Path) -> None:
    with running_pool(tmp_path, EVICTING_FLAGS) as (master, segment):
        # Nine tenths of the provider (the rest is the allocator's margin): far above the master's
        # high watermark of one half.
        slots = PROVIDER_BYTES // SLOT_BYTES * 9 // 10
        level = Level(master, segment, num_slots=slots)
        assert level.configure() == 0
        level.host.write(0, b"\x7e" * SLOT_BYTES)
        for first in range(0, slots, ROWS_PER_OP):
            level.run(PUT, list(range(first, min(slots, first + ROWS_PER_OP))))
        time.sleep(EVICTION_SETTLE_S)
        metrics = master.metrics()
        assert metrics.get("master_evicted_key_count", 0) == 0
        assert metrics["master_key_count"] == slots
        for first in range(0, slots, ROWS_PER_OP):
            level.run(GET, list(range(first, min(slots, first + ROWS_PER_OP))))
        assert level.io.fatal_records() == []
        level.close()


def test_remove_all_leaves_no_key(tmp_path: Path) -> None:
    with running_pool(tmp_path, RECIPE_FLAGS) as (master, segment):
        level = Level(master, segment)
        assert level.configure() == 0
        level.run(GET, list(range(ROWS_PER_OP)))  # read leases do not stop a forced removal
        assert level.io.remove_all() == NUM_SLOTS
        assert master.metrics()["master_key_count"] == 0
        level.close()


def test_an_overcommitted_provider_fails_preallocation(tmp_path: Path) -> None:
    with running_pool(tmp_path, RECIPE_FLAGS) as (master, segment):
        level = Level(master, segment, num_slots=2 * PROVIDER_BYTES // SLOT_BYTES)
        assert level.configure() == -200  # NO_AVAILABLE_HANDLE
        level.close()
        assert master.metrics()["master_key_count"] == 0

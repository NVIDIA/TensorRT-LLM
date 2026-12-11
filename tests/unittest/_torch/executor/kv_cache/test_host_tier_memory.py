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

import mmap

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache import host_tier_memory

pytestmark = pytest.mark.cpu_only


def test_opt_ins_are_off_unless_set_to_one(monkeypatch):
    for name in (host_tier_memory.DROP_PAGE_CACHE_ENV, host_tier_memory.COLLAPSE_ENV):
        monkeypatch.delenv(name, raising=False)
    assert not host_tier_memory.drop_page_cache_enabled()
    assert not host_tier_memory.collapse_enabled()
    monkeypatch.setenv(host_tier_memory.DROP_PAGE_CACHE_ENV, "0")
    monkeypatch.setenv(host_tier_memory.COLLAPSE_ENV, "true")
    assert not host_tier_memory.drop_page_cache_enabled()
    assert not host_tier_memory.collapse_enabled()
    monkeypatch.setenv(host_tier_memory.DROP_PAGE_CACHE_ENV, "1")
    monkeypatch.setenv(host_tier_memory.COLLAPSE_ENV, "1")
    assert host_tier_memory.drop_page_cache_enabled()
    assert host_tier_memory.collapse_enabled()


def test_drop_page_cache_keeps_file_contents(tmp_path):
    payload = bytes(range(256)) * 4096
    nested = tmp_path / "shard"
    nested.mkdir()
    (nested / "weights.bin").write_bytes(payload)
    (tmp_path / "config.json").write_text("{}")
    host_tier_memory.drop_page_cache([str(tmp_path), None, str(tmp_path / "missing")])
    assert (nested / "weights.bin").read_bytes() == payload
    assert (tmp_path / "config.json").read_text() == "{}"


def test_collapse_targets_only_new_mappings_and_keeps_data():
    before = host_tier_memory.anonymous_mappings()
    size = 128 << 20
    region = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    try:
        for offset in range(0, size, mmap.PAGESIZE):
            region[offset] = offset // mmap.PAGESIZE % 251
        new = [r for r in host_tier_memory.anonymous_mappings() if r not in set(before)]
        assert any(end - begin >= size for begin, end in new)
        # Collapsing may fail for lack of free huge pages; it must never alter the data.
        host_tier_memory.collapse_new_mappings(before)
        assert all(
            region[offset] == offset // mmap.PAGESIZE % 251
            for offset in range(0, size, mmap.PAGESIZE)
        )
    finally:
        region.close()


def test_numa_reserve_is_off_unless_set(monkeypatch):
    monkeypatch.delenv(host_tier_memory.NUMA_RESERVE_ENV, raising=False)
    assert host_tier_memory.numa_reserve_bytes() == 0
    assert not host_tier_memory.numa_reserve_enabled()
    for text in ("", "0", "-3", "abc", "nan", "inf", "1:0", "1:abc", "x:16", "-1:16", "1:16,2"):
        monkeypatch.setenv(host_tier_memory.NUMA_RESERVE_ENV, text)
        assert host_tier_memory.numa_reserve_bytes() == 0
        assert host_tier_memory.numa_reserve_bytes(1) == 0
        assert not host_tier_memory.numa_reserve_enabled()
    monkeypatch.setenv(host_tier_memory.NUMA_RESERVE_ENV, "1.5")
    assert host_tier_memory.numa_reserve_bytes() == 3 << 29
    assert host_tier_memory.numa_reserve_bytes(0) == 3 << 29
    assert host_tier_memory.numa_reserve_bytes(1) == 3 << 29
    assert host_tier_memory.numa_reserve_enabled()
    monkeypatch.setenv(host_tier_memory.NUMA_RESERVE_ENV, " 1:16, 3:0.5 ")
    assert host_tier_memory.numa_reserve_enabled()
    assert host_tier_memory.numa_reserve_bytes() == 0
    assert host_tier_memory.numa_reserve_bytes(0) == 0
    assert host_tier_memory.numa_reserve_bytes(1) == 16 << 30
    assert host_tier_memory.numa_reserve_bytes(3) == 1 << 29
    assert not hasattr(host_tier_memory, "NUMA_CENSUS_ENV")


def test_acquire_skips_unlisted_node(monkeypatch):
    monkeypatch.setattr(host_tier_memory, "cpu_numa_node", lambda: 0)
    monkeypatch.setenv(host_tier_memory.NUMA_RESERVE_ENV, "1:16")
    assert host_tier_memory.acquire_numa_reserve(rank=0) is None


def test_cgroup_memory_text_is_well_formed():
    text = host_tier_memory._cgroup_memory_text()
    assert text == "cgroup -" or (text.startswith("cgroup current ") and text.endswith(" GiB"))


def test_parse_cpulist():
    assert host_tier_memory._parse_cpulist("0-3,8,10-11\n") == [0, 1, 2, 3, 8, 10, 11]
    assert host_tier_memory._parse_cpulist("") == []


def test_reserve_holds_local_pages_and_releases():
    node = host_tier_memory.cpu_numa_node()
    if node is None or host_tier_memory._syscall_numbers() is None:
        pytest.skip("process affinity spans several NUMA nodes or mbind is unknown here")
    size = 64 << 20
    reserve = host_tier_memory.LocalNumaReserve.acquire(rank=0, requested=size)
    if reserve is None:
        pytest.skip("no free memory or mbind refused on this host")
    try:
        assert reserve.node == node and 0 < reserve.size <= size
        nodes = host_tier_memory.page_nodes(
            [reserve._addr + off for off in range(0, reserve.size, 1 << 20)]
        )
        assert nodes and all(n == node for n in nodes)
    finally:
        reserve.release()
        reserve.release()  # idempotent


def test_numa_census_counts_new_resident_mapping():
    before = host_tier_memory.anonymous_mappings()
    size = 128 << 20
    region = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    try:
        for offset in range(0, size, mmap.PAGESIZE):
            region[offset] = 1
        per_node = host_tier_memory.numa_census(before, rank=0)
        assert sum(per_node.values()) >= size / (1 << 30) - 1e-9
        # Container seccomp profiles may refuse move_pages (EPERM): then every sample is unresolved.
        if per_node.get(-1, 0.0) < sum(per_node.values()):
            assert sum(v for k, v in per_node.items() if k >= 0) > 0
    finally:
        region.close()

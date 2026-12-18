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
"""The directory's bounded memories (kv_pool/directory.py `_remember`): lost rows' and ends' miss reasons (`_gone`,
`_gone_end`, gone_keep), segments' last moves off their ranks (`_moved_at`, PULL_BAD_MOVES), the ends of hand-offs
without one (`_no_end_keys`, NO_END_KEEP). Each keeps its newest entries, a re-remembered key as the newest, and drops
its oldest in O(1): a plain dict's first key is found by a scan over the deleted slots in front of it -- at 65,536
under steady churn ~12 us an entry on x86, and a bind whose context write evicts drops ~140 rows."""

__extra_import_path__ = ["."]

import time
from types import SimpleNamespace

import pytest
from directory_fakes import Pool, kd

pytestmark = pytest.mark.cpu_only


def test_each_memory_keeps_its_newest_in_order(monkeypatch):
    monkeypatch.setattr(kd, "PULL_BAD_MOVES", 3)
    monkeypatch.setattr(kd, "NO_END_KEEP", 3)
    d = Pool(gone_keep=3).d
    for i in range(5):
        d._remember(d._gone, b"r%d" % i, ("evicted", i), d.gone_keep)
        d._remember(d._gone_end, b"e%d" % i, "evicted", d.gone_keep)
        d._note_moved(SimpleNamespace(key=b"m%d" % i), "gen_move", None)
    assert list(d._gone) == [b"r2", b"r3", b"r4"] and list(d._gone_end) == [b"e2", b"e3", b"e4"]
    assert list(d._moved_at) == [b"m2", b"m3", b"m4"]
    d._remember(
        d._gone, b"r2", ("short_tail", 7), d.gone_keep
    )  # a key again: the newest, its value the new one
    d._remember(d._gone, b"r5", ("evicted", 5), d.gone_keep)
    assert list(d._gone) == [b"r4", b"r2", b"r5"] and d._gone[b"r2"] == ("short_tail", 7)
    blocks = [bytes([i]) * kd.HB for i in range(5)]
    for i in range(5):
        d._no_end("sig_bad", 1, b"".join(blocks[: i + 1]), i + 1)
    assert list(d._no_end_keys) == blocks[2:]


def test_dropping_the_oldest_does_not_scan_the_deleted_slots():
    """At the default bound under steady churn a remembered entry costs about what the dict's own insert does (each
    run's ratio to a plain insert of the same keys; a scan over the deleted slots is ~100x)."""
    d = Pool().d
    keep = d.gone_keep
    keys = [i.to_bytes(16, "little") for i in range(keep + 120_000)]
    for k in keys[:keep]:
        d._remember(d._gone, k, ("evicted", 1), keep)
    t0 = time.perf_counter()
    for k in keys[keep:]:
        d._remember(d._gone, k, ("evicted", 1), keep)
    took = time.perf_counter() - t0
    plain = {}
    t0 = time.perf_counter()
    for k in keys[keep:]:
        plain.pop(k, None)
        plain[k] = ("evicted", 1)
    base = time.perf_counter() - t0
    assert len(d._gone) == keep and next(iter(d._gone)) == keys[120_000]
    assert took < 20 * base, (took, base)

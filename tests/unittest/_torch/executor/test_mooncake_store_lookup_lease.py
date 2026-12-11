# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lease-bounded lookup reuse: reuse from any start block, and the lease-age guard at lookup and at load.

Every answer must still be what a probe of every key answers now, and nothing reused may be older than the master's
KV lease allows when its load reads it. CPU only, on the in-process fake store.
"""

import time

import pytest
from test_mooncake_store_connector import (  # noqa: F401 (fixtures)
    fake_store,
    make_layout,
    make_window_layout,
    make_worker,
    store_config,
)
from test_mooncake_store_lookup_keys import RANKS, Clock, hashes_for, set_mode, widen

from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _switches_off(monkeypatch):
    for name in (
        worker_module.LOOKUP_STAGED_ENV,
        worker_module.LOOKUP_REUSE_MS_ENV,
        worker_module.LOOKUP_LEASE_MS_ENV,
        worker_module.STORED_FROM_LOADS_ENV,
    ):
        monkeypatch.delenv(name, raising=False)


def store_run(fake_store, peers, hashes, blocks):  # noqa: F811
    for block in blocks:
        for namespace in peers[0]:
            fake_store.objects.add(namespace.key(hashes[block]))


def probed(fake_store):  # noqa: F811
    return sum(len(call) for call in fake_store.exist_calls)


# ---- reuse from any start block ----


def test_a_later_start_reuses_a_run_confirmed_from_block_0(store_config, fake_store):  # noqa: F811
    clock = Clock()
    with make_worker(fake_store, layout=make_layout()) as worker:
        peers = widen(worker)
        set_mode(worker, staged=False, reuse_ms=40000, clock=clock)
        hashes = hashes_for(200)
        store_run(fake_store, peers, hashes, range(150))
        assert worker.count_prefix_hit(hashes) == 150  # first_block 0: anchor = hashes[0]
        fake_store.exist_calls.clear()
        clock.now += 10
        # A partial device hit of 20 blocks: candidates start at block 20, anchored on block 0's hash.
        assert worker.count_prefix_hit(hashes[20:], anchor=hashes[0], first_block=20) == 130
        assert probed(fake_store) == (200 - 150) * RANKS
        assert worker._run_reuse.reused_blocks == 130


def test_without_the_anchor_or_with_another_one_nothing_is_reused(store_config, fake_store):  # noqa: F811
    with make_worker(fake_store, layout=make_layout()) as worker:
        peers = widen(worker)
        set_mode(worker, staged=False, reuse_ms=40000)
        hashes = hashes_for(200)
        store_run(fake_store, peers, hashes, range(150))
        assert worker.count_prefix_hit(hashes) == 150
        assert worker.count_prefix_hit(hashes[20:], first_block=20) == 130
        assert worker._run_reuse.reused_blocks == 0
        assert worker.count_prefix_hit(hashes[30:], anchor=b"other", first_block=30) == 120
        assert worker._run_reuse.reused_blocks == 0


def test_a_run_from_a_higher_start_does_not_cover_lower_blocks(store_config, fake_store):  # noqa: F811
    with make_worker(fake_store, layout=make_layout()) as worker:
        peers = widen(worker)
        set_mode(worker, staged=False, reuse_ms=40000)
        hashes = hashes_for(200)
        store_run(fake_store, peers, hashes, range(150))
        assert worker.count_prefix_hit(hashes[20:], anchor=hashes[0], first_block=20) == 130
        fake_store.exist_calls.clear()
        # Block 15 left the pool since; a lookup from block 10 must see it, not borrow the run that started at 20.
        for namespace in peers[0]:
            fake_store.objects.discard(namespace.key(hashes[15]))
        assert worker.count_prefix_hit(hashes[10:], anchor=hashes[0], first_block=10) == 5
        assert worker._run_reuse.reused_blocks == 0


def test_anchored_reuse_needs_the_same_last_block(store_config, fake_store):  # noqa: F811
    with make_worker(fake_store, layout=make_layout()) as worker:
        peers = widen(worker)
        set_mode(worker, staged=False, reuse_ms=40000)
        hashes = hashes_for(200)
        store_run(fake_store, peers, hashes, range(150))
        assert worker.count_prefix_hit(hashes) == 150
        other = hashes[:100] + hashes_for(
            100, salt=7
        )  # same anchor, different tokens from block 100 on
        store_run(fake_store, peers, other, range(100, 120))
        assert worker.count_prefix_hit(other[20:], anchor=other[0], first_block=20) == 100
        assert worker._run_reuse.reused_blocks == 0


def test_windowed_find_prefix_hit_takes_the_anchor(store_config, fake_store):  # noqa: F811
    with make_worker(fake_store, layout=make_window_layout()) as worker:
        set_mode(worker, staged=True, reuse_ms=40000)
        hashes = hashes_for(40)
        plain = worker.find_prefix_hit(hashes[8:], 8, 0)
        anchored = worker.find_prefix_hit(hashes[8:], 8, 0, anchor=hashes[0])
        assert plain == anchored
        assert worker._lookup_anchor is None  # cleared after the lookup


# ---- lease-age guard ----


def test_reuse_above_the_unleased_maximum_is_clamped(store_config, fake_store, monkeypatch):  # noqa: F811
    monkeypatch.setenv(worker_module.LOOKUP_REUSE_MS_ENV, "40000")
    with make_worker(fake_store, layout=make_layout()) as worker:
        assert worker._lookup_lease_s is None
        assert worker._run_reuse._ttl == pytest.approx(worker_module.REUSE_MS_UNLEASED_MAX / 1e3)
    monkeypatch.setenv(worker_module.LOOKUP_LEASE_MS_ENV, "60000")
    with make_worker(fake_store, layout=make_layout()) as worker:
        assert worker._lookup_lease_s == 60.0
        assert worker._run_reuse._ttl == 40.0


def test_reuse_must_stay_a_margin_below_the_lease(store_config, fake_store, monkeypatch):  # noqa: F811
    monkeypatch.setenv(worker_module.LOOKUP_REUSE_MS_ENV, "58000")
    monkeypatch.setenv(worker_module.LOOKUP_LEASE_MS_ENV, "60000")
    with pytest.raises(AssertionError):
        with make_worker(fake_store, layout=make_layout()):
            pass


def test_a_loader_backlog_shortens_what_a_lookup_may_reuse(store_config, fake_store):  # noqa: F811
    clock = Clock()
    with make_worker(fake_store, layout=make_layout()) as worker:
        peers = widen(worker)
        set_mode(worker, staged=False, reuse_ms=40000, clock=clock)
        worker._lookup_lease_s = 60.0
        hashes = hashes_for(200)
        store_run(fake_store, peers, hashes, range(150))
        assert worker._reuse_max_age() == pytest.approx(
            55.0, abs=0.1
        )  # idle loader: lease - margin
        assert worker.count_prefix_hit(hashes) == 150
        clock.now += 30
        # A load queued 20 s ago and recent loads of 2 s: 60 - 5 - (20 + 2 x 2) = 31 s, so 30 s is still reusable.
        worker._load_pending_at.append(time.monotonic() - 20)
        worker._load_busy_recent.append(2.0)
        assert worker._reuse_max_age() == pytest.approx(31.0, abs=0.2)
        assert worker.count_prefix_hit(hashes) == 150
        assert worker._run_reuse.reused_blocks == 150
        # Two more queued loads: 60 - 5 - (20 + 4 x 2) = 27 s < 30 s: nothing reused, every key asked again.
        worker._load_pending_at.extend([time.monotonic(), time.monotonic()])
        fake_store.exist_calls.clear()
        assert worker.count_prefix_hit(hashes) == 150
        assert probed(fake_store) == 200 * RANKS
        assert worker._run_reuse.reused_blocks == 150


def test_no_lease_knob_means_no_backlog_bound(store_config, fake_store):  # noqa: F811
    with make_worker(fake_store, layout=make_layout()) as worker:
        set_mode(worker, staged=False, reuse_ms=1000)
        assert worker._reuse_max_age() is None
        assert worker._lease_expiring(1e6) is False


def test_lease_expiring_threshold(store_config, fake_store):  # noqa: F811
    with make_worker(fake_store, layout=make_layout()) as worker:
        set_mode(worker, staged=False, reuse_ms=40000)
        worker._lookup_lease_s = 60.0
        # 40 + wait + 1 >= 60 - 1  <=>  wait >= 18
        assert worker._lease_expiring(17.9) is False
        assert worker._lease_expiring(18.0) is True


def _transfers(worker, hashes):
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import (
        PageTransfer,
        RequestTransfers,
    )

    return RequestTransfers(
        request_id=1,
        pages=[
            PageTransfer(layer_group_id=0, page_index=i, block_hash=h) for i, h in enumerate(hashes)
        ],
    )


def test_load_reprobe_passes_when_every_page_is_there(store_config, fake_store):  # noqa: F811
    with make_worker(fake_store, layout=make_layout()) as worker:
        hashes = hashes_for(3)
        fake_store.objects.update(worker._namespaces[0].key(h) for h in hashes)
        fake_store.exist_calls.clear()
        worker._load_pages([_transfers(worker, hashes)], None, 0, reprobe=True)
        assert probed(fake_store) == 3
        assert worker._lease_reprobes == 1


def test_load_reprobe_fails_stop_on_a_page_gone(store_config, fake_store):  # noqa: F811
    with make_worker(fake_store, layout=make_layout()) as worker:
        hashes = hashes_for(3)
        fake_store.objects.update(worker._namespaces[0].key(h) for h in hashes[:2])
        with pytest.raises(RuntimeError, match="left the pool before their load"):
            worker._load_pages([_transfers(worker, hashes)], None, 0, reprobe=True)

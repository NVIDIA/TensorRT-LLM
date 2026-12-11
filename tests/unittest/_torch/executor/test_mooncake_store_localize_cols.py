# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TRTLLM_MOONCAKE_STORE_LOCALIZE_COLUMNS (default off; exact): localize reads the page columns the columnar wire decode
(TRTLLM_KV_CONNECTOR_META_WIRE) keeps, instead of re-reading block ordinal, layer group and slot from every page.

1. with the knob, a metadata that crossed the wire and is localized from its columns gives exactly the transfers and
   counters of the same metadata localized from its page objects (PGFIX_FAST modes 1 and 2, same and divergent slots,
   locked and unlocked pages), and every decoded entry was served from its columns (no page column read);
2. the same holds through the commit-swap re-check that follows;
3. a load with no slot here raises the same error;
4. guards: knob off keeps no columns; a page list replaced after the decode falls back to reading the pages;
5. mock FAIL: columns that disagree with the pages (one slot off) give a different result, which the comparison catches.
"""

import copy
import random

import pytest
from test_mooncake_store_connector import (  # noqa: F401 (fixtures)
    fake_store,
    make_layout,
    make_worker,
    store_config,
)
from test_mooncake_store_pgfix_fast import (
    lookup,
    make_manager,
    random_cache,
    random_pages,
    run_localize,
)

from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import metadata as metadata_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import (
    MooncakeStoreMetadata,
    PageTransfer,
    PrefixLoadTransfers,
    RequestTransfers,
)

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def columns_on(monkeypatch):
    monkeypatch.setattr(metadata_module, "_LOCALIZE_COLUMNS", True)
    monkeypatch.setattr(worker_module, "_LOCALIZE_COLUMNS", True)


def _metadata(rng, caches, divergent):
    rids = list(range(7))  # 5 and 6 have no cache on this rank

    def transfers(rid, load):
        return RequestTransfers(rid, random_pages(rng, caches.get(rid), divergent, load=load))

    return MooncakeStoreMetadata(
        loads=[transfers(r, True) for r in rng.sample(rids[:5], 2)],
        saves=[transfers(r, False) for r in rng.sample(rids, 4)],
        prefix_loads=[
            PrefixLoadTransfers(100 + r, bool(r % 2), transfers(r, True))
            for r in rng.sample(rids[:5], 2)
        ],
    )


def _over_the_wire(metadata):
    return MooncakeStoreMetadata.from_wire(metadata.to_wire())


def _entries(metadata):
    return [*metadata.loads, *metadata.saves, *(x.transfers for x in metadata.prefix_loads)]


@pytest.mark.parametrize("divergent", [False, True], ids=["same_slots", "divergent"])
@pytest.mark.parametrize("unlocked_share", [0.0, 0.3], ids=["all_locked", "some_unlocked"])
def test_columns_localize_like_the_pages(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    columns_on,
    monkeypatch,
    divergent,
    unlocked_share,  # noqa: F811
):
    rng = random.Random(4321 + 7 * divergent + int(10 * unlocked_share))
    reads = [0]
    real_columns = worker_module.MooncakeStoreConnectorWorker._page_columns

    def counting(pages):
        reads[0] += 1
        return real_columns(pages)

    with make_worker(fake_store, layout=make_layout()) as worker:
        for trial in range(40):
            caches = {
                rid: random_cache(rng, rng.randint(1, 60), unlocked_share, rng.choice([0, 7]))
                for rid in range(5)
            }
            manager = make_manager(caches)
            metadata = _metadata(rng, caches, divergent)
            for mode in (1, 2):
                monkeypatch.setattr(metadata_module, "_LOCALIZE_COLUMNS", False)
                want = run_localize(worker, _over_the_wire(copy.deepcopy(metadata)), manager, mode)
                monkeypatch.setattr(metadata_module, "_LOCALIZE_COLUMNS", True)
                crossed = _over_the_wire(copy.deepcopy(metadata))
                nonempty = sum(1 for e in _entries(crossed) if e.pages)
                assert all(hasattr(e, "_wire_cols") for e in _entries(crossed))
                worker._localize_col_entries = 0
                reads[0] = 0
                monkeypatch.setattr(worker, "_page_columns", counting)
                got = run_localize(worker, crossed, manager, mode)
                assert got == want, (trial, mode)
                assert worker._localize_col_entries == nonempty and reads[0] == 0, (trial, mode)
                assert worker._pgfix_mismatches == 0


def test_the_commit_recheck_after_a_columns_localize_is_unchanged(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    columns_on,
    monkeypatch,  # noqa: F811
):
    rng = random.Random(99)
    with make_worker(fake_store, layout=make_layout()) as worker:
        for trial in range(30):
            caches = {rid: random_cache(rng, rng.randint(1, 40), 0.2, 0) for rid in range(5)}
            manager = make_manager(caches)
            metadata = _metadata(rng, caches, True)
            out = []
            for columns in (False, True):
                monkeypatch.setattr(metadata_module, "_LOCALIZE_COLUMNS", columns)
                crossed = _over_the_wire(copy.deepcopy(metadata))
                run_localize(worker, crossed, manager, 1)
                checked = worker._recheck_after_commit_fast(
                    crossed.saves, {}, lookup(manager), True
                )
                out.append(
                    [
                        (
                            e.request_id,
                            [(p.layer_group_id, p.page_index, p.block_ordinal) for p in e.pages],
                        )
                        for e in checked
                    ]
                )
            assert out[0] == out[1], trial


def test_a_load_with_no_slot_here_raises_the_same_error(store_config, fake_store, columns_on):  # noqa: F811
    caches = {0: random_cache(random.Random(5), 4, 0.0, 0)}
    caches[0].attached[0][2] = -1
    caches[0].locked[0][2] = False
    manager = make_manager(caches)
    metadata = MooncakeStoreMetadata(
        loads=[RequestTransfers(0, [PageTransfer(b"h" * 16, 0, 77, 2)])]
    )
    with make_worker(fake_store, layout=make_layout()) as worker:
        with pytest.raises(RuntimeError, match="has no page for block 2 of layer group 0"):
            run_localize(worker, _over_the_wire(metadata), manager, 1)


def test_guards_off_and_replaced_list(store_config, fake_store, monkeypatch):  # noqa: F811
    rng = random.Random(7)
    caches = {rid: random_cache(rng, 20, 0.0, 0) for rid in range(5)}
    metadata = _metadata(rng, caches, True)
    monkeypatch.setattr(metadata_module, "_LOCALIZE_COLUMNS", False)
    assert not any(hasattr(e, "_wire_cols") for e in _entries(_over_the_wire(metadata)))
    monkeypatch.setattr(metadata_module, "_LOCALIZE_COLUMNS", True)
    monkeypatch.setattr(worker_module, "_LOCALIZE_COLUMNS", True)
    crossed = _over_the_wire(copy.deepcopy(metadata))
    for entry in _entries(crossed):
        entry.pages = list(entry.pages)  # a new list: the kept columns no longer describe it
    with make_worker(fake_store, layout=make_layout()) as worker:
        worker._localize_col_entries = 0
        want = run_localize(worker, crossed, make_manager(caches), 1)
        assert worker._localize_col_entries == 0
        monkeypatch.setattr(worker_module, "_LOCALIZE_COLUMNS", False)
        ref = run_localize(worker, _over_the_wire(copy.deepcopy(metadata)), make_manager(caches), 1)
        assert want == ref


def test_mock_fail_columns_that_disagree_with_the_pages_are_caught(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    columns_on,
    monkeypatch,  # noqa: F811
):
    rng = random.Random(11)
    caches = {rid: random_cache(rng, 30, 0.0, 0) for rid in range(5)}
    manager = make_manager(caches)
    metadata = _metadata(rng, caches, False)
    with make_worker(fake_store, layout=make_layout()) as worker:
        monkeypatch.setattr(metadata_module, "_LOCALIZE_COLUMNS", False)
        want = run_localize(worker, _over_the_wire(copy.deepcopy(metadata)), manager, 1)
        monkeypatch.setattr(metadata_module, "_LOCALIZE_COLUMNS", True)
        crossed = _over_the_wire(copy.deepcopy(metadata))
        for entry in _entries(crossed):
            if len(entry.pages):
                ordinals, groups, slots = entry._wire_cols
                entry._wire_cols = (ordinals, groups, slots + 1)  # one slot off: a column that lies
                break
        got = run_localize(worker, crossed, manager, 1)
        assert got != want

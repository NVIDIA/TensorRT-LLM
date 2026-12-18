# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The device-to-host meter (kv_pool.note_d2h / d2h_bytes; measurement only, every arm: the executor's iteration line
reads it, profiling._d2h_fields), on CPU over the context side's World: a turn's copy-on-save counts exactly the bytes
of the copies it queued into host memory as "save", a later turn's read-back exactly the bytes it copied into the
check area as "readback" -- each once, when queued; the loads' host-to-device copies count nowhere. (The Mooncake
connector's copy-on-save counts as "save" too: test_mooncake_store_copy_on_save_wait, on a GPU.)"""

__extra_import_path__ = ["."]

import pytest

xxhash = pytest.importorskip("xxhash")
from ctx_fakes import FA, WIN, World, chain, snapshot_blocks  # noqa: E402
from dataplane_fakes import load_kv_pool  # noqa: E402

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor import kv_pool  # noqa: E402


@pytest.fixture
def world():
    w = World()
    yield w
    w.close()


def test_a_turns_saves_and_a_later_turns_read_back_count_the_bytes_they_copy_to_the_host(world):
    w = world
    page = {g: w.layout.group(g).page_bytes for g in (FA, WIN)}
    hashes = chain(14, 1)
    before = kv_pool.d2h_bytes()
    w.store(hashes, 10)
    after = kv_pool.d2h_bytes()
    saved = after["save"] - before["save"]
    # 10 FA pages into the signing ring and the window snapshot's pages into its write target, nothing else
    assert saved == 10 * page[FA] + len(snapshot_blocks(10)) * page[WIN]
    assert saved == w.pool.counts["save_bytes"]  # (the same copies, counted again once they ran)
    assert after["readback"] == before["readback"] and after["precopy"] == before["precopy"]

    w.pool.lookup_ahead(2, 502, hashes, 13)
    w.pump()
    w.pool.note_unit(2, 14, snapshot_blocks(14), bind=False)
    win = snapshot_blocks(10)
    w.pool.bind(2, 0, 10, {WIN: win}, snapshot=win)
    w.pump()
    placed = [(FA, b, b) for b in range(10)] + [(WIN, b, b) for b in win]
    result = w.pool.load(2, [(g, hashes[b], i) for g, b, i in placed], w.load_copier)
    assert result.ok and result.readback_pages == len(placed)
    loaded = kv_pool.d2h_bytes()
    assert loaded["readback"] - after["readback"] == 10 * page[FA] + len(win) * page[WIN]
    assert loaded["save"] == after["save"]  # a load's own copies are host-to-device: not counted


def test_the_meter_adds_by_kind_and_refuses_an_unknown_kind():
    before = kv_pool.d2h_bytes()
    kv_pool.note_d2h("precopy", 4096)
    kv_pool.note_d2h("save", 1)
    after = kv_pool.d2h_bytes()
    assert set(after) == set(kv_pool.D2H_KINDS) == {"save", "readback", "precopy"}
    assert (after["precopy"] - before["precopy"], after["save"] - before["save"]) == (4096, 1)
    with pytest.raises(KeyError):
        kv_pool.note_d2h("load", 1)

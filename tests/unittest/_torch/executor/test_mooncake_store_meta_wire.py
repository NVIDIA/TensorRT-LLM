# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Columnar metadata wire format (TRTLLM_KV_CONNECTOR_META_WIRE=1, default off): exact.

1. `MooncakeStoreMetadata.to_wire` / `from_wire` through pickle rebuild an equal object for random metadata and for
   the scheduler's own: the same lists in the same order, every field the same value AND type (int stays int, bool
   stays bool, hashes byte-identical); hashes of different lengths, empty hashes, bools and values past int64 fall
   back to the objects, still exact;
2. through the connector manager's `handle_metadata`: every follower binds metadata equal to the leader's, the leader
   binds a shallow copy (never the object its scheduler keeps), only the wire form crosses the broadcast, and with
   the knob off the objects cross as before;
3. a mock FAIL: a decoder that swaps two columns is caught by the comparison of (1).
"""

import copy
import os
import pickle
import random
from types import SimpleNamespace

import pytest
from test_mooncake_store_connector import TOKENS_PER_BLOCK as TPB
from test_mooncake_store_connector import (  # noqa: F401
    make_request,
    make_scheduler,
    request_data,
    store_config,
)

from tensorrt_llm._torch.pyexecutor.connectors import kv_cache_connector as kvc
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import SchedulerOutput
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import metadata as md

pytestmark = pytest.mark.cpu_only


def _random_metadata(rng):
    hashes = [os.urandom(32) for _ in range(24)]

    def transfers(n):
        out = []
        for _ in range(n):
            pages = [
                md.PageTransfer(
                    rng.choice(hashes),
                    rng.randrange(3),
                    rng.choice([rng.randrange(100000), 2**31 - 1, -1]),
                    rng.choice([-1, rng.randrange(4096)]),
                )
                for _ in range(rng.randrange(0, 60))
            ]
            out.append(md.RequestTransfers(rng.randrange(1 << 40), pages))
        return out

    return md.MooncakeStoreMetadata(
        loads=transfers(rng.randrange(4)),
        saves=transfers(rng.randrange(6)),
        prefix_loads=[
            md.PrefixLoadTransfers(rng.randrange(1000), rng.random() < 0.5, t) for t in transfers(3)
        ],
        retires=[
            md.WindowRetire(
                rng.randrange(50), 9, os.urandom(32), 3, [os.urandom(32), os.urandom(32)]
            )
        ]
        if rng.random() < 0.5
        else [],
    )


def _through_the_wire(metadata):
    return md.MooncakeStoreMetadata.from_wire(
        pickle.loads(pickle.dumps(metadata.to_wire(), protocol=5))
    )


def _assert_identical(got, want):
    """Equal, and every field of the same type (a dataclass compares 1 == True)."""
    assert got == want
    for got_list, want_list in (
        (got.loads, want.loads),
        (got.saves, want.saves),
        ([p.transfers for p in got.prefix_loads], [p.transfers for p in want.prefix_loads]),
    ):
        assert len(got_list) == len(want_list)
        for g, w in zip(got_list, want_list):
            assert type(g.request_id) is type(w.request_id)
            for gp, wp in zip(g.pages, w.pages):
                for name in ("block_hash", "layer_group_id", "page_index", "block_ordinal"):
                    assert type(getattr(gp, name)) is type(getattr(wp, name)), name
                assert bytes(gp.block_hash) == bytes(wp.block_hash)
    for g, w in zip(got.prefix_loads, want.prefix_loads):
        assert type(g.is_async) is type(w.is_async) and type(g.reservation_id) is type(
            w.reservation_id
        )


@pytest.mark.parametrize("seed", range(20))
def test_random_metadata_round_trips_exactly(seed):
    metadata = _random_metadata(random.Random(seed))
    wire = metadata.to_wire()
    assert wire[2][0] == "columns" or not metadata.saves
    _assert_identical(_through_the_wire(metadata), metadata)


def test_the_schedulers_own_metadata_round_trips_exactly(store_config):  # noqa: F811
    scheduler = make_scheduler(store_config, hit_blocks=2)
    tokens = list(range(5 * TPB))
    scheduler.get_num_new_matched_tokens(make_request(1, tokens), 0)
    scheduler.get_num_new_matched_tokens(make_request(2, tokens + [7]), 0)
    metadata = scheduler.build_connector_meta(
        SchedulerOutput(
            new_requests=[
                request_data(1, tokens, [10, 11, 12, 13, 14]),
                request_data(2, tokens + [7], [20, 21, 22, 23, 24, 25]),
            ]
        )
    )
    assert metadata.loads and metadata.saves
    _assert_identical(_through_the_wire(metadata), metadata)


@pytest.mark.parametrize(
    "pages",
    [
        [md.PageTransfer(b"ab", 0, 1, 2), md.PageTransfer(b"abc", 0, 1, 2)],  # hash lengths differ
        [md.PageTransfer(b"", 0, 1, 2)],  # empty hash
        [md.PageTransfer(b"ab", True, 1, 2)],  # a bool where an int goes
        [md.PageTransfer(b"ab", 0, 1 << 70, 2)],  # past int64
    ],
    ids=["mixed_hash_lengths", "empty_hash", "bool_field", "past_int64"],
)
def test_unusual_values_fall_back_to_the_objects_and_stay_exact(pages):
    metadata = md.MooncakeStoreMetadata(saves=[md.RequestTransfers(1, pages)])
    assert metadata.to_wire()[2][0] == "objects"
    _assert_identical(_through_the_wire(metadata), metadata)


def test_empty_metadata_round_trips():
    _assert_identical(_through_the_wire(md.MooncakeStoreMetadata()), md.MooncakeStoreMetadata())
    assert not _through_the_wire(md.MooncakeStoreMetadata())


def test_mock_fail_a_decoder_that_swaps_two_columns_is_caught(monkeypatch):
    metadata = _random_metadata(random.Random(99))
    original = md._decode_transfers

    def swapped(wire):
        if wire[0] != "columns":
            return original(wire)
        head, groups, slots, ordinals = wire[:6], wire[6], wire[7], wire[8]
        return original((*head, groups, ordinals, slots))

    monkeypatch.setattr(md, "_decode_transfers", swapped)
    with pytest.raises(AssertionError):
        _assert_identical(_through_the_wire(metadata), metadata)


# ---- through the connector manager ----


class _Wire:
    """`mpi_broadcast` stand-in: the leader's object goes through pickle, as mpi4py's bcast does."""

    def __init__(self):
        self.sent = None

    def __call__(self, obj, root=0):
        if obj is not None:
            self.sent = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
            return obj  # the root keeps its own object (mpi4py returns it unchanged)
        return pickle.loads(self.sent)


def _rank(scheduler, output):
    bound = []
    worker = SimpleNamespace(
        bind_allocation_fence=lambda fence: None,
        bind_connector_meta=bound.append,
    )
    manager = SimpleNamespace(
        scheduler=scheduler,
        worker=worker,
        enable_attention_dp=False,
        _scheduler_output=output,
        _bound_prefix_load_ids=set(),
        _allocation_fence=None,
        _execution_stream=None,
        _local_page_indices=None,
    )
    manager._run_on_leader = (
        lambda f, follower=None, keep_root=False: kvc.KvCacheConnectorManager._run_on_leader(
            manager, f, follower, keep_root
        )
    )
    return manager, bound


@pytest.mark.parametrize("wire_on", [True, False])
def test_followers_bind_what_the_leader_built(store_config, monkeypatch, wire_on):  # noqa: F811
    monkeypatch.setattr(kvc, "_META_WIRE", wire_on)
    wire = _Wire()
    monkeypatch.setattr(kvc, "mpi_broadcast", wire)
    scheduler = make_scheduler(store_config, hit_blocks=2)
    tokens = list(range(5 * TPB))
    scheduler.get_num_new_matched_tokens(make_request(1, tokens), 0)
    output = SchedulerOutput(new_requests=[request_data(1, tokens, [10, 11, 12, 13, 14])])

    leader, leader_bound = _rank(scheduler, output)
    monkeypatch.setattr(kvc, "mpi_rank", lambda: 0)
    kvc.KvCacheConnectorManager.handle_metadata(leader)
    built = scheduler._last_meta
    follower, follower_bound = _rank(None, copy.copy(output))
    monkeypatch.setattr(kvc, "mpi_rank", lambda: 1)
    kvc.KvCacheConnectorManager.handle_metadata(follower)

    assert len(leader_bound) == len(follower_bound) == 1
    _assert_identical(follower_bound[0], built)
    _assert_identical(leader_bound[0], built)
    sent = pickle.loads(wire.sent)
    if wire_on:
        assert (
            leader_bound[0] is not built
        )  # a shallow copy, as META_BCAST_KEEP_ROOT gives the leader
        assert isinstance(sent, kvc._MetaWire) and sent.keep is None  # only the wire form crossed
        assert len(wire.sent) < len(pickle.dumps(built, protocol=pickle.HIGHEST_PROTOCOL)) * 2
    else:
        assert isinstance(sent, md.MooncakeStoreMetadata)

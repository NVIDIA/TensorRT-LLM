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
"""Unit tests for chain mode's configuration and host tier.

Runs without a Mooncake installation and without a GPU.
"""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import (
    KvCacheConnectorShutdownIncomplete,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import settings, validation
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.chain import HostChain
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.config import (
    DEFAULT_STAGING_BUFFER_BYTES,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import (
    MooncakeStoreMetadata,
    PageTransfer,
    RequestTransfers,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.worker import (
    MooncakeStoreConnectorWorker,
)
from tensorrt_llm.llmapi.llm_args import KvCacheConfig, MooncakeStoreConfig
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheTier

pytestmark = pytest.mark.cpu_only

GIB = 1 << 30

# ---- the mooncake_store block ----


@pytest.mark.parametrize(
    "fields, error",
    [
        ({"host_tier_chain": True, "exclusive_pool": True}, None),
        ({"exclusive_pool": True}, "exclusive_pool needs host_tier_chain"),
        (
            {"host_tier_chain": True, "exclusive_pool": True, "exclusive_delete_delay_s": 3.0},
            None,
        ),
        ({"exclusive_delete_delay_s": 0}, "greater than 0"),
    ],
    ids=["both", "exclusive_alone", "delete_delay", "no_delete_delay"],
)
def test_chain_fields_of_the_mooncake_store_block(fields, error):
    if error is None:
        config = MooncakeStoreConfig(pool="127.0.0.1:50051", model_key="model", **fields)
        assert {name: getattr(config, name) for name in fields} == fields
    else:
        with pytest.raises(ValueError, match=error):
            MooncakeStoreConfig(pool="127.0.0.1:50051", model_key="model", **fields)


# ---- native host tier under the connector ----


def manager_with_tiers(*tiers, fingerprint=None):
    config = SimpleNamespace(cache_tiers=[SimpleNamespace(tier=tier) for tier in tiers])
    return SimpleNamespace(
        impl=SimpleNamespace(init_config=config), cold_page_encoding_fingerprint=fingerprint
    )


PLAIN_LAYOUT = SimpleNamespace(page_codec=None)


def chain_worker(saves=True, manager=None, host_tier_chain=True, loads=True, staging=False):
    worker = object.__new__(MooncakeStoreConnectorWorker)
    worker._host_tier_chain = host_tier_chain
    worker._config = SimpleNamespace(
        role=SimpleNamespace(saves=saves, loads=loads),
        stage_through_host=staging,
        staging_buffer_bytes=DEFAULT_STAGING_BUFFER_BYTES,
    )
    worker._kv_cache_manager = manager
    worker._addressing = None
    worker._rank = 0
    return worker


def test_without_chain_mode_the_native_tiers_go_off():
    config = KvCacheConfig(host_cache_size=4 * GIB)
    settings.disable_native_kv_offload(config)
    assert (config.host_cache_size, config.disk_cache_size) == (0, 0)
    assert not chain_worker(host_tier_chain=False).accepts_cache_tiers_below_gpu


@pytest.mark.parametrize("host_cache_size", [4 * GIB, None])
def test_chain_mode_keeps_the_host_tier_for_a_writing_role(host_cache_size):
    config = KvCacheConfig(host_cache_size=host_cache_size)
    settings.disable_native_kv_offload(config, keep_host_tier=True)
    assert config.host_cache_size == host_cache_size
    assert chain_worker(saves=True).accepts_cache_tiers_below_gpu
    assert not chain_worker(saves=False).accepts_cache_tiers_below_gpu


@pytest.mark.parametrize(
    "manager, layout, error",
    [
        (manager_with_tiers(CacheTier.GPU_MEM, CacheTier.HOST_MEM), PLAIN_LAYOUT, None),
        (manager_with_tiers(CacheTier.GPU_MEM), PLAIN_LAYOUT, "needs a host cache tier"),
        (None, PLAIN_LAYOUT, "needs a host cache tier"),
        (
            manager_with_tiers(CacheTier.GPU_MEM, CacheTier.HOST_MEM, CacheTier.DISK),
            PLAIN_LAYOUT,
            "a tier below it",
        ),
        (
            manager_with_tiers(CacheTier.GPU_MEM, CacheTier.HOST_MEM, fingerprint="nvfp4"),
            PLAIN_LAYOUT,
            "cold-page codec",
        ),
        (
            manager_with_tiers(CacheTier.GPU_MEM, CacheTier.HOST_MEM),
            SimpleNamespace(page_codec=object()),
            "cold-page codec",
        ),
    ],
    ids=["host_tier", "gpu_only", "no_manager", "disk_tier", "manager_codec", "layout_codec"],
)
def test_the_chain_needs_a_host_tier_of_plain_pages(manager, layout, error, monkeypatch):
    checked = []
    monkeypatch.setattr(
        HostChain,
        "checked_segments",
        staticmethod(lambda manager, layout: checked.append((manager, layout))),
    )
    worker = chain_worker(manager=manager)
    if error is None:
        assert worker._chain_manager(layout) is manager
        # The cold-page layout is checked here, before the worker registers anything.
        assert checked == [(manager, layout)]
    else:
        with pytest.raises(RuntimeError, match=error):
            worker._chain_manager(layout)


def test_a_refused_chain_shuts_the_worker_down():
    """With host_cache_size=0 the chain is refused; the process-wide worker must not keep the store and manager."""
    worker = chain_worker(manager=manager_with_tiers(CacheTier.GPU_MEM))
    worker.shutdown = Mock()
    with pytest.raises(RuntimeError, match="needs a host cache tier"):
        worker.register_kv_cache_layout(PLAIN_LAYOUT)
    assert worker._addressing is None
    worker.shutdown.assert_called_once_with()


@pytest.mark.parametrize(
    "accepts, host_cache_size, expected",
    [(True, None, None), (True, 4 * GIB, 4 * GIB), (False, 4 * GIB, 0)],
    ids=["chain_auto", "chain_explicit", "no_chain"],
)
def test_the_executor_overrides_follow_the_connector(accepts, host_cache_size, expected):
    config = KvCacheConfig(host_cache_size=host_cache_size)
    connector = SimpleNamespace(capacity_only=False, accepts_cache_tiers_below_gpu=accepts)
    settings.apply_connector_overrides(config, connector)
    assert config.host_cache_size == expected


@pytest.mark.parametrize("spare, fits", [(0, True), (-1, False)], ids=["fits", "one_byte_short"])
@pytest.mark.parametrize("host_tier", [0, 8 * GIB], ids=["auto_host_tier", "explicit_host_tier"])
def test_the_node_budget_counts_every_rank_s_chain(spare, fits, host_tier):
    config = SimpleNamespace(
        global_segment_size=0,
        stage_through_host=False,
        role=SimpleNamespace(loads=True, saves=True),
    )
    available = validation.NODE_BUDGET_RESERVE_BYTES + 2 * (4 * GIB + host_tier) + spare
    check = lambda: validation.validate_node_budget(  # noqa: E731
        config,
        ranks_on_node=2,
        available_bytes=available,
        chain_bytes_per_rank=4 * GIB,
        host_tier_bytes_per_rank=host_tier,
    )
    if fits:
        check()
    else:
        with pytest.raises(ValueError, match="cannot afford"):
            check()


def test_a_follower_applies_a_map_only_iteration():
    """A tensor-parallel follower has no scheduler; the map reaches its chain through the metadata."""
    worker = chain_worker()
    applied = []
    worker._chain = SimpleNamespace(apply_map=applied.extend)
    metadata = MooncakeStoreMetadata(chain_map=[(b"radix-a", b"\xaa" * 8)])
    assert metadata, "a map-only iteration is still work"
    worker.bind_connector_meta(metadata)
    assert applied == [(b"radix-a", b"\xaa" * 8)]


def test_an_exclusive_pool_keeps_the_pool_copies_of_multimodal_loads() -> None:
    worker = chain_worker()
    removed = []
    worker._chain = SimpleNamespace(exclusive=True, on_loaded=removed.extend)
    worker._codec = None
    worker._load_staging = None
    worker._batch_size = 8
    # The load state `__init__` sets: no background error, no stats, no restart.
    worker._load_lock = threading.Lock()
    worker._load_error = None
    worker._unsettled_write = False
    worker._load_stats = None
    worker._tensor_parallel_peers = False
    worker._recover_failed_loads = False
    worker._failed_load_requests = set()
    worker._egm_direct = False
    worker._store = SimpleNamespace(
        batch_get_into_multi_buffers=lambda keys, addresses, sizes: [1] * len(keys)
    )
    worker.get_allocation_fence = lambda: (lambda request_ids: None)
    # One page per transfer, matching the one key `_resolve` emits for it.
    loads = [
        RequestTransfers(1, [PageTransfer(b"h1", 0, 0)]),
        RequestTransfers(2, [PageTransfer(b"h2", 0, 1)], keep_pool_copy=True),
    ]
    worker.get_connector_meta = lambda: MooncakeStoreMetadata(loads=loads)
    worker._resolve_pages = lambda transfers: [(f"k{t.request_id}", 0, 0) for t in transfers]
    worker._resolve = lambda transfers: (
        [f"k{t.request_id}" for t in transfers],
        [[0] for _ in transfers],
        [[1] for _ in transfers],
        len(transfers),
    )
    worker.start_load_kv(None)
    assert removed == ["k1"]


def test_an_exclusive_pool_deduplicates_shared_prefix_keys_across_loads():
    worker = chain_worker()
    removed = []
    worker._chain = SimpleNamespace(exclusive=True, on_loaded=removed.extend)
    worker._codec = None
    worker._load_staging = None
    worker._batch_size = 8
    worker._load_lock = threading.Lock()
    worker._load_error = None
    worker._unsettled_write = False
    worker._load_stats = None
    worker._recover_failed_loads = False
    worker._failed_load_requests = set()
    worker._store = SimpleNamespace(
        batch_get_into_multi_buffers=lambda keys, addresses, sizes: [1] * len(keys)
    )
    def noop_fence(request_ids):
        return None

    worker.get_allocation_fence = lambda: noop_fence
    loads = [
        RequestTransfers(1, [PageTransfer(b"shared", 0, 0), PageTransfer(b"h1", 0, 1)]),
        RequestTransfers(2, [PageTransfer(b"shared", 0, 2), PageTransfer(b"h2", 0, 3)]),
    ]
    worker.get_connector_meta = lambda: MooncakeStoreMetadata(loads=loads)
    worker._resolve_pages = lambda transfers: [
        (p.block_hash.decode(), 0, 0) for t in transfers for p in t.pages
    ]
    worker._resolve = lambda transfers: (
        [p.block_hash.decode() for t in transfers for p in t.pages],
        [[0] for t in transfers for _ in t.pages],
        [[1] for t in transfers for _ in t.pages],
        sum(len(t.pages) for t in transfers),
    )
    worker.start_load_kv(None)
    assert removed == ["shared", "h1", "h2"]


def test_the_worker_reports_a_chain_that_did_not_stop():
    """The executor then keeps the KV cache manager, and the ring with it, allocated."""
    worker = chain_worker()
    chain = SimpleNamespace(shutdown=lambda: False)
    worker._chain = chain
    with pytest.raises(KvCacheConnectorShutdownIncomplete):
        worker.shutdown()
    assert worker._chain is chain


@pytest.mark.parametrize(
    "loads, staging, staging_pools",
    [(True, False, 0), (True, True, 2), (False, True, 1)],
    ids=["no_staging", "both_directions", "save_only"],
)
def test_pinned_host_bytes_count_the_ring_and_each_staging_pool(loads, staging, staging_pools):
    """The automatic host tier is sized before staging is allocated, so staging is reported up front."""
    worker = chain_worker(loads=loads, staging=staging)
    assert worker.pinned_host_bytes == (
        HostChain.pinned_bytes() + staging_pools * DEFAULT_STAGING_BUFFER_BYTES
    )
    # The startup node budget counts staging on its own, so it is given the ring alone.
    assert worker._chain_ring_bytes == HostChain.pinned_bytes()
    assert chain_worker(saves=False, staging=staging).pinned_host_bytes == 0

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

"""End-to-end Python tests for KVCacheManagerV2 unified-pool extensions (E1-E8)."""

import ctypes
import struct
import unittest

import torch
from cuda.bindings import driver as cuda_driver

try:
    from kv_cache_manager_v2 import (
        AttentionLayerConfig,
        Batch,
        BufferConfig,
        CacheTier,
        ColdOverflowCommitSpec,
        ColdOverflowQuota,
        CompactEventOp,
        CompactEventSink,
        CompactEventSinkConfig,
        GpuCacheTierConfig,
        HostCacheTierConfig,
        KVCacheManager,
        KVCacheManagerConfig,
        PageRun,
        ReuseScope,
        SparseCacheConfig,
        SsmLayerConfig,
        _cpp_introspection,
        sequence_to_blockchain_keys,
    )
except ImportError:
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        AttentionLayerConfig,
        Batch,
        BufferConfig,
        CacheTier,
        ColdOverflowCommitSpec,
        ColdOverflowQuota,
        CompactEventOp,
        CompactEventSink,
        CompactEventSinkConfig,
        GpuCacheTierConfig,
        HostCacheTierConfig,
        KVCacheManager,
        KVCacheManagerConfig,
        PageRun,
        ReuseScope,
        SparseCacheConfig,
        SsmLayerConfig,
        _cpp_introspection,
        sequence_to_blockchain_keys,
    )


def _ensure_cuda_context():
    torch.cuda.set_device(0)
    torch.empty(1, device="cuda")
    return torch.cuda.Stream()


def _fill_gpu_slot(
    mgr, slot_id: int, value: int, num_bytes: int, stream, layer_id: int = 0, role: str = "key"
):
    base = mgr.get_mem_pool_base_address(layer_id, role)
    stride = mgr.get_page_stride(layer_id, role)
    (err,) = cuda_driver.cuMemsetD8Async(
        base + slot_id * stride, value, num_bytes, stream.cuda_stream
    )
    assert err == cuda_driver.CUresult.CUDA_SUCCESS
    stream.synchronize()


def _read_gpu_byte(
    mgr, slot_id: int, offset: int, stream, layer_id: int = 0, role: str = "key"
) -> int:
    base = mgr.get_mem_pool_base_address(layer_id, role)
    stride = mgr.get_page_stride(layer_id, role)
    buf = ctypes.c_uint8(0)
    (err,) = cuda_driver.cuMemcpyDtoHAsync(
        ctypes.addressof(buf), base + slot_id * stride + offset, 1, stream.cuda_stream
    )
    assert err == cuda_driver.CUresult.CUDA_SUCCESS
    stream.synchronize()
    return buf.value


class TestKVCacheManagerV2Extensions(unittest.TestCase):
    def setUp(self):
        self.stream = _ensure_cuda_context()

    def tearDown(self):
        self.stream.synchronize()

    def test_e1_host_slot_pool_and_cold_sub_pool_offsets(self):
        cfg = KVCacheManagerConfig(
            tokens_per_block=4,
            cache_tiers=[
                GpuCacheTierConfig(quota=16 << 20),
                HostCacheTierConfig(quota=32 << 20),
            ],
            layers=[
                AttentionLayerConfig(
                    layer_id=0,
                    buffers=[
                        BufferConfig(role="key", size=16384),
                        BufferConfig(role="scale", size=4096),
                    ],
                )
            ],
        )
        mgr = KVCacheManager(cfg)
        try:
            hot = mgr.get_pool_group_descs(0)
            self.assertEqual(len(hot), 1)
            self.assertEqual(hot[0].cache_level, 0)
            self.assertEqual(hot[0].cold_page_bytes, 0)
            self.assertEqual(len(hot[0].pools), 2)

            cold = mgr.get_pool_group_descs(1)
            self.assertEqual(len(cold), 1)
            self.assertEqual(cold[0].cache_level, 1)
            self.assertEqual(cold[0].pools[0].storage_medium, CacheTier.HOST_MEM)
            self.assertGreater(cold[0].pools[0].base_address, 0)
            self.assertEqual(cold[0].cold_page_bytes, 16384 + 4096)
            self.assertEqual(len(cold[0].cold_sub_pool_offsets), 2)
            self.assertEqual(cold[0].cold_sub_pool_offsets[0].cold_page_offset, 0)
            self.assertEqual(
                cold[0].cold_sub_pool_offsets[1].cold_page_offset,
                cold[0].cold_sub_pool_offsets[0].hot_page_bytes,
            )

            layout = mgr.get_cold_page_layout(0)
            self.assertIsNotNone(layout)
            self.assertEqual(layout.cold_page_bytes, 16384 + 4096)
        finally:
            mgr.shutdown()

    def test_e2_cold_lease_and_pinned_cold_slot_concurrent_promote(self):
        cfg = KVCacheManagerConfig(
            tokens_per_block=4,
            cache_tiers=[
                GpuCacheTierConfig(quota=4 << 20),
                HostCacheTierConfig(quota=16 << 20),
            ],
            layers=[
                AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=2 << 20)])
            ],
        )
        mgr = KVCacheManager(cfg)
        try:
            scope = ReuseScope()
            toks_a = [10, 11, 12, 13]
            toks_b = [20, 21, 22, 23, 24, 25, 26, 27]

            req_a = mgr.create_kv_cache(scope)
            self.assertTrue(req_a.resume(self.stream.cuda_stream))
            self.assertTrue(req_a.resize(4, 4))
            _fill_gpu_slot(
                mgr, req_a.get_aggregated_page_indices(0, 0)[0], 0x5A, 2 << 20, self.stream
            )
            req_a.commit(toks_a, is_end=True)
            desc_a = mgr.describe_prefix(req_a)
            key_a = desc_a.blocks[0].block_key
            req_a.close()

            req_b = mgr.create_kv_cache(scope)
            self.assertTrue(req_b.resume(self.stream.cuda_stream))
            self.assertTrue(req_b.resize(8, 8))
            req_b.commit(toks_b, is_end=True)
            req_b.close()

            bad = mgr.page_leases.try_lease_by_resident(
                mgr.boot_id + 1, [key_a], [0], allow_cold_level=True
            )
            self.assertTrue(bad.boot_id_mismatch)
            self.assertIsNone(bad.lease_id)

            res = mgr.page_leases.try_lease_by_resident(
                mgr.boot_id, [key_a], [0], allow_cold_level=True
            )
            self.assertFalse(res.boot_id_mismatch)
            self.assertIsNotNone(res.lease_id)
            self.assertEqual(len(res.entries), 1)
            self.assertTrue(res.entries[0].is_cold)
            self.assertEqual(res.entries[0].cache_level, 1)
            self.assertEqual(len(res.contiguous_spans), 1)

            cold_pg = mgr.get_pool_group_descs(1)[0]
            cold_ptr = (
                cold_pg.pools[0].base_address + res.entries[0].slot_id * cold_pg.cold_page_bytes
            )
            self.assertEqual(ctypes.c_uint8.from_address(cold_ptr).value, 0x5A)

            req_c = mgr.create_kv_cache(scope, toks_a)
            self.assertTrue(req_c.resume(self.stream.cuda_stream))
            self.assertEqual(
                _read_gpu_byte(mgr, req_c.get_aggregated_page_indices(0, 0)[0], 0, self.stream),
                0x5A,
            )
            self.assertEqual(ctypes.c_uint8.from_address(cold_ptr).value, 0x5A)

            self.assertEqual(mgr.page_leases.give_back([res.lease_id]), [True])
            req_c.close()
        finally:
            mgr.shutdown()

    def test_e3_e4_priority_drop_and_host_retained_copy(self):
        sink = CompactEventSink(CompactEventSinkConfig(worker_id=7, boot_id=123))
        cfg = KVCacheManagerConfig(
            tokens_per_block=4,
            cold_tier_offload_min_priority=30,
            cache_tiers=[
                GpuCacheTierConfig(quota=4 << 20),
                HostCacheTierConfig(
                    quota=8 << 20, keep_copy_after_restore=True, protected_copy_fraction=1.0
                ),
            ],
            layers=[
                AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=2 << 20)])
            ],
        )
        mgr = KVCacheManager(cfg, event_manager=sink)
        try:
            scope = ReuseScope()
            toks_a = [101, 102, 103, 104]
            toks_c = [301, 302, 303, 304]

            req_a = mgr.create_kv_cache(scope)
            self.assertTrue(req_a.resume(self.stream.cuda_stream))
            self.assertTrue(req_a.resize(4, 4))
            _fill_gpu_slot(
                mgr, req_a.get_aggregated_page_indices(0, 0)[0], 0x42, 2 << 20, self.stream
            )
            req_a.commit(toks_a, is_end=True)
            key_a = mgr.describe_prefix(req_a).blocks[0].block_key
            req_a.close()

            req_b = mgr.create_kv_cache(scope)
            self.assertTrue(req_b.resume(self.stream.cuda_stream))
            self.assertTrue(req_b.resize(8, 8))
            req_b.close()

            req_a2 = mgr.create_kv_cache(scope, toks_a)
            self.assertTrue(req_a2.resume(self.stream.cuda_stream))
            hc = _cpp_introspection.retained_copy_counters(mgr, 1)
            self.assertEqual(hc["retained"], 1)
            self.assertEqual(hc["created"], 1)
            self.assertEqual(mgr.get_storage_statistics(1)[0].retained_copies, 1)

            shadow = mgr.page_leases.try_lease_by_resident(
                mgr.boot_id, [key_a], [0], allow_cold_level=True, prefer_cold_shadow=True
            )
            self.assertIsNotNone(shadow.lease_id)
            self.assertTrue(shadow.entries[0].is_cold_shadow)
            mgr.page_leases.give_back([shadow.lease_id])
            req_a2.close()

            req_b2 = mgr.create_kv_cache(scope)
            self.assertTrue(req_b2.resume(self.stream.cuda_stream))
            self.assertTrue(req_b2.resize(8, 8))
            req_b2.close()
            hc2 = _cpp_introspection.retained_copy_counters(mgr, 1)
            self.assertEqual(hc2["reused"], 1)

            req_c = mgr.create_kv_cache(scope)
            self.assertTrue(req_c.resume(self.stream.cuda_stream))
            self.assertTrue(req_c.resize(4, 4))
            req_c.commit(toks_c, is_end=True)
            key_c = mgr.describe_prefix(req_c).blocks[0].block_key
            req_c.close()

            self.assertEqual(
                mgr.update_block_priorities([key_c], [0], 0, expected_min_priority=30), 1
            )
            self.assertEqual(mgr.get_storage_statistics(0)[0].transient_slots, 1)

            raw = sink.drain_raw_bytes()
            self.assertEqual(len(raw) % 40, 0)
            found_prio = False
            for off in range(0, len(raw), 40):
                bkey, op, tier, prio, grp, exact_end = struct.unpack_from("<32sBBBBI", raw, off)
                if op == int(CompactEventOp.PRIORITY_UPDATED.value) and bkey == key_c and prio == 0:
                    found_prio = True
            self.assertTrue(found_prio)
        finally:
            mgr.shutdown()

    def test_e5_cold_overflow_lease_and_e8_watermarks_offload(self):
        cfg = KVCacheManagerConfig(
            tokens_per_block=4,
            cache_tiers=[
                GpuCacheTierConfig(quota=8 << 20),
                HostCacheTierConfig(quota=16 << 20),
            ],
            layers=[
                AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=2 << 20)])
            ],
        )
        mgr = KVCacheManager(cfg)
        try:
            self.assertIsNone(
                mgr.allocate_cold_overflow_lease(0, 2, ColdOverflowQuota(max_borrowed_slots=1))
            )

            desc = mgr.allocate_cold_overflow_lease(0, 1)
            self.assertIsNotNone(desc)
            self.assertEqual(len(desc.slot_addresses), 1)
            ctypes.memset(desc.slot_addresses[0], 0x9E, desc.cold_page_bytes)

            scope = ReuseScope()
            toks = [500, 501, 502, 503]
            keys = list(sequence_to_blockchain_keys(4, scope, toks))
            spec = ColdOverflowCommitSpec(
                reuse_scope=scope,
                parent_key=keys[0][1],
                block_key=keys[1][1],
                tokens=toks,
                cache_group=0,
                priority=35,
            )
            res = mgr.commit_cold_overflow_lease(desc.lease_id, [spec], quiesced=True)
            self.assertEqual(res.committed, 1)
            self.assertEqual(mgr.probe_reuse(scope, toks), 4)

            req = mgr.create_kv_cache(scope, toks)
            self.assertTrue(req.resume(self.stream.cuda_stream))
            self.assertEqual(
                _read_gpu_byte(mgr, req.get_aggregated_page_indices(0, 0)[0], 0, self.stream),
                0x9E,
            )
            req.close()

            ab = mgr.allocate_cold_overflow_lease(0, 1)
            self.assertIsNotNone(ab)
            self.assertFalse(mgr.abort_cold_overflow_lease(ab.lease_id, quiesced=False))
            self.assertTrue(mgr.abort_cold_overflow_lease(ab.lease_id, quiesced=True))

            mgr.set_queued_demand_slots(0, 0, 9)
            self.assertEqual(mgr.get_storage_statistics(0)[0].queued_demand_slots, 9)
            offloaded = mgr.offload_to_cold_async(0, 1, chunk_size=1)
            self.assertGreaterEqual(offloaded, 1)
        finally:
            mgr.shutdown()

    def test_e6_e7_hybrid_ssm_describe_prefix_and_leases(self):
        sink = CompactEventSink(
            CompactEventSinkConfig(worker_id=1, boot_id=2, max_replay_bytes=8192)
        )
        cfg = KVCacheManagerConfig(
            tokens_per_block=4,
            commit_min_snapshot=True,
            cache_tiers=[
                GpuCacheTierConfig(quota=6 << 20),
                HostCacheTierConfig(quota=4 << 20),
            ],
            layers=[
                AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=1 << 20)]),
                SsmLayerConfig(layer_id=1, buffers=[BufferConfig(role="ssm_state", size=2 << 20)]),
            ],
        )
        mgr = KVCacheManager(cfg, event_manager=sink)
        try:
            scope = ReuseScope()
            toks = [800, 801, 802, 803, 804, 805, 806, 807]
            req = mgr.create_kv_cache(scope)
            self.assertTrue(req.resume(self.stream.cuda_stream))
            self.assertTrue(req.resize(8, 8))
            req.commit(toks, is_end=True)

            pdesc = mgr.describe_prefix(req)
            self.assertEqual(pdesc.described_tokens, 8)
            self.assertEqual(len(pdesc.blocks), 2)
            self.assertEqual(pdesc.legal_recovery_points[-1], 8)

            # Verify sink.config returns an isolated copy (mutations do not corrupt internal ring config).
            cfg_copy = sink.config
            orig_cap = cfg_copy.ring_capacity
            cfg_copy.ring_capacity = 9999999
            self.assertEqual(sink.config.ring_capacity, orig_cap)

            batch = sink.drain_batch()
            self.assertIsNotNone(batch)
            self.assertEqual(batch.header.seq_no, 1)
            self.assertEqual(len(batch.serialize()), 72 + len(batch.events) * 40)
            self.assertEqual(len(sink.replay_from(1)), 1)

            res = mgr.page_leases.try_lease_by_resident(
                mgr.boot_id, [pdesc.blocks[1].block_key], [0, 1], allow_cold_level=True
            )
            self.assertIsNotNone(res.lease_id)
            self.assertEqual(len(res.entries), 2)
            self.assertEqual(mgr.page_leases.give_back([res.lease_id]), [True])
            req.close()
        finally:
            mgr.shutdown()

    def test_e7_sparse_batch_barrier(self):
        cfg = KVCacheManagerConfig(
            tokens_per_block=4,
            cache_tiers=[GpuCacheTierConfig(quota=16 << 20)],
            layers=[
                AttentionLayerConfig(
                    layer_id=0,
                    buffers=[
                        BufferConfig(role="dense_k", size=4096, is_sparse=False),
                        BufferConfig(role="key", size=4096, is_sparse=True),
                    ],
                    sparse_cache=SparseCacheConfig(
                        num_selected_blocks=4, max_cached_units=8, unit_tokens=4
                    ),
                )
            ],
        )
        mgr = KVCacheManager(cfg)
        try:
            batch = Batch(mgr, self.stream.cuda_stream, mgr.sparse_index_table_specs(), 2, 8)
            req = mgr.create_kv_cache(ReuseScope())
            self.assertTrue(req.resume(self.stream.cuda_stream))
            self.assertTrue(req.resize(4, 4))
            req.commit([900, 901, 902, 903], is_end=False)
            batch.add_kv_cache(req)
            self.assertTrue(req.resize(5, 4))
            batch.publish()
            batch.wait_published()
            self.assertTrue(req.resize(5, 5))
            req.stop_committing()
            batch.publish()
            batch.wait_published()

            name = mgr.page_leases.name_of(req)
            pages = req.get_aggregated_page_indices(0, 0)
            lease0 = mgr.page_leases.lease(name, [PageRun(0, 0, [pages[0]])], False)
            self.assertIsNotNone(lease0)
            self.assertEqual(mgr.page_leases.give_back([lease0]), [True])

            self.assertIsNone(mgr.page_leases.lease(name, [PageRun(0, 1, [pages[1]])], False))
            # include_partial_units=False & unit_tokens=4 -> flushing 5 leaves partial unit unflushed.
            batch.flush_sparse_units([5, 0])
            self.assertIsNone(mgr.page_leases.lease(name, [PageRun(0, 1, [pages[1]])], False))
            for t in (6, 7, 8):
                self.assertTrue(req.resize(t, t - 1))
                batch.publish()
                batch.wait_published()
                if t == 8:
                    batch.flush_sparse_units([8, 0])
                self.assertTrue(req.resize(t, t))
            pages_full = req.get_aggregated_page_indices(0, 0)
            lease1 = mgr.page_leases.lease(name, [PageRun(0, 1, [pages_full[1]])], False)
            self.assertIsNotNone(lease1)
            self.assertEqual(mgr.page_leases.give_back([lease1]), [True])

            batch.remove_kv_cache(req)
            req.close()
            del batch
        finally:
            mgr.shutdown()


if __name__ == "__main__":
    unittest.main()

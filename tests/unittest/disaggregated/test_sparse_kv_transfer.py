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

"""Memory descriptors and logical completion for mixed host/device KV handoffs."""

import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from tensorrt_llm._torch.disaggregation.base import TokenRange
from tensorrt_llm._torch.disaggregation.base.agent import MemoryType, TransferRequestCreationError
from tensorrt_llm._torch.disaggregation.base.backend import CacheKind
from tensorrt_llm._torch.disaggregation.base.transfer import SessionStatus
from tensorrt_llm._torch.disaggregation.native import transfer as transfer_mod
from tensorrt_llm._torch.disaggregation.native.extent import Chunk
from tensorrt_llm._torch.disaggregation.native.fabric_writer import coalesce
from tensorrt_llm._torch.disaggregation.native.mixers.attention.spec import AttentionInfo
from tensorrt_llm._torch.disaggregation.native.peer import PeerRegistrar
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
from tensorrt_llm._torch.disaggregation.resource.kv_extractor import (
    KVRegionExtractorV1,
    build_page_table_from_manager,
)
from tensorrt_llm._torch.disaggregation.resource.page import (
    BUFFER_ENTRY_DTYPE,
    AttentionLayerGroup,
    KVCachePageTable,
    LocalLayer,
    MapperKind,
    PhysicalPool,
    PhysicalPoolGroup,
    PoolView,
)
from tensorrt_llm._torch.disaggregation.resource.utils import get_unique_pool_memory_descs
from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2, Role
from tensorrt_llm.disaggregated_params import DisaggregatedParams
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheTier

pytestmark = pytest.mark.cpu_only


def _manager(offload: bool) -> Mock:
    roles = ("compress", "compress_scale", "indexer")
    sizes = (288 * 32, 36 * 32, 144 * 32)
    layers = [
        SimpleNamespace(
            layer_id=layer,
            window_size=None,
            buffers=[
                SimpleNamespace(role=role, is_sparse=offload and role != "indexer")
                for role in roles
            ],
        )
        for layer in range(2)
    ]
    coalesced = [
        SimpleNamespace(
            single_buffer_size=size,
            buffer_ids=[SimpleNamespace(layer_id=layer, role=role) for layer in range(2)],
        )
        for role, size in zip(roles, sizes)
    ]
    impl = SimpleNamespace(
        init_config=SimpleNamespace(tokens_per_block=128, layers=layers),
        layer_grouping=((0, 1),),
        buffer_grouping=(
            tuple(
                SimpleNamespace(layer_id=layer, role=role) for layer in range(2) for role in roles
            ),
        ),
        pool_group_descs=[
            SimpleNamespace(
                pool_group_index=0,
                num_slots=4,
                pools=[
                    SimpleNamespace(
                        base_address=0x100000 * (i + 1),
                        slot_bytes=2 * size,
                        # Offloaded sparse buffers are host memory; the indexer stays on the GPU.
                        storage_medium=(
                            CacheTier.HOST_MEM
                            if offload and role != "indexer"
                            else CacheTier.GPU_MEM
                        ),
                    )
                    for i, (role, size) in enumerate(zip(roles, sizes))
                ],
                slot_desc=SimpleNamespace(
                    variants=[SimpleNamespace(layer_group_id=0, coalesced_buffers=coalesced)]
                ),
            )
        ],
    )
    # The page-table builder accepts only a KVCacheManagerV2.
    return Mock(
        spec=KVCacheManagerV2,
        dkv=None,
        independent_draft_layer_ids=frozenset(),
        get_disagg_pool_view_partition=None,
        get_disagg_ignored_roles=lambda: frozenset(),
        impl=impl,
        pp_layers=[0, 1],
        num_kv_heads_per_layer=[1, 1],
        mixed_precision_high_layers={},
        get_disagg_role_mapper_kinds=lambda: {Role.ALL: MapperKind.REPLICATED},
        get_disagg_role_layouts=lambda: {},
        get_disagg_draft_layout=lambda: None,
        num_locality_domains=1,
    )


def _rank_info(name: str, page_table: KVCachePageTable) -> RankInfo:
    return RankInfo(
        instance_name=name,
        instance_rank=0,
        tp_size=1,
        tp_rank=0,
        pp_size=1,
        pp_rank=0,
        layer_num_per_pp=[
            len(
                {
                    layer.global_layer_id
                    for group in page_table.layer_groups
                    for layer in group.local_layers
                }
            )
        ],
        sender_endpoints=["sender"],
        self_endpoint="receiver",
        transfer_engine_info=b"",
        device_id=3,
        attention=AttentionInfo(1, page_table.tokens_per_block, 512, 1, False, True),
        page_table=page_table,
    )


def _sender_and_meta(
    src: KVCachePageTable,
    dst: KVCachePageTable,
    src_blocks: list[np.ndarray] | None = None,
    dst_blocks: list[np.ndarray] | None = None,
    device_id: int = 3,
    prompt_len: int | None = None,
    dkv_size: int = 1,
    dkv_rank: int = 0,
    cp_size: int = 1,
    cp_rank: int = 0,
) -> tuple[transfer_mod.Sender, transfer_mod.WriteMeta]:
    sender = object.__new__(transfer_mod.Sender)
    sender._shutdown = True
    sender._sessions_lock = threading.Lock()
    source = _rank_info("ctx", src)
    source.device_id = device_id
    source.tp_size = source.dkv_size = dkv_size
    source.tp_rank = source.instance_rank = dkv_rank
    # Exercise the metadata exchange, including memory types.
    destination = _rank_info("gen", dst)
    destination.cp_size = cp_size
    destination.cp_rank = destination.instance_rank = cp_rank
    destination.device_id = device_id
    if dkv_size > 1 and cp_size == 1:
        destination.attention.enable_attention_dp = True
        destination.dp_size = destination.tp_size
    sender._registrar = PeerRegistrar(source, KVRegionExtractorV1(src))
    sender._registrar.register("gen", cp_rank, RankInfo.from_bytes(destination.to_bytes()))
    src_blocks = src_blocks if src_blocks is not None else [np.array([1, 3], dtype=np.int64)]
    dst_blocks = dst_blocks if dst_blocks is not None else [np.array([2, 0], dtype=np.int64)]
    if prompt_len is None:
        prompt_len = len(src_blocks[0]) * src.tokens_per_block * dkv_size
    if dkv_size > 1:
        tx = object.__new__(KvCacheTransceiverV2)
        tx._page_table = src
        tx._kv_cache_manager = SimpleNamespace(
            dkv=SimpleNamespace(
                size=dkv_size,
                rank=dkv_rank,
                tokens_per_block=src.tokens_per_block,
                life_cycles=(0,),
            )
        )
        tx._reuse_adapter = SimpleNamespace(
            tokens_per_block=src.tokens_per_block,
            get_block_ordinals=lambda req, idx, group: src_blocks[idx],
        )
        chunk = tx._create_chunk(
            SimpleNamespace(prompt_len=prompt_len, is_generation_only_request=False)
        )
        # The sender must retain a snapshot when the cache reuses these slots.
        for slots in src_blocks:
            slots.fill(-1)
    else:
        chunk = Chunk(
            src_blocks, [group.kind for group in src.layer_groups], TokenRange(0, prompt_len), True
        )
    task = transfer_mod.KVSendTask(chunk, DisaggregatedParams(disagg_request_id=401), 0, prompt_len)
    task._unique_rid = 401
    req_info = transfer_mod.RecvReqInfo(1, "gen", cp_rank, dst_blocks, 401)
    meta = sender._build_kv_write_meta(task, req_info)
    sender._enforce_physical_ownership = True
    sender._ownership_poisoned = None
    sender._ownership_poison_lock = threading.Lock()
    return sender, meta


def _mla_table(host_layers: tuple[int, ...] = ()) -> KVCachePageTable:
    """MLA owner layers, index keys, and a padded slot stride. View order differs from pool order."""
    owners = [i for i in range(72) if i not in range(39, 72, 4) and i not in host_layers]
    index = [i for i in range(72) if i < 17 or (i - 17) % 4 >= 2]
    local_ids = list(reversed(range(72))) if host_layers else list(range(72))
    group = AttentionLayerGroup(
        pool_group_idx=0,
        local_layers=[LocalLayer(lid, gid) for gid, lid in enumerate(local_ids)],
        kv_head_num_per_rank=1,
    )
    pools = []
    for pool_id, (layers, width, role) in enumerate(
        ((owners, 656, Role.KEY), (index, 132, Role.INDEX_KEY), (host_layers, 656, Role.KEY))
    ):
        if not layers:
            continue
        size = width * 32
        pools.append(
            PhysicalPool(
                base_address=(pool_id + 1) << 24,
                slot_bytes=len(layers) * size,
                slot_stride_bytes=len(layers) * size + 256,
                num_slots=4,
                memory_type="DRAM" if pool_id == 2 else "VRAM",
            )
        )
        replicated = role == Role.INDEX_KEY
        entries = [(local_ids[layer], i * size, size) for i, layer in enumerate(layers)]
        # One peer partitions the same physical index pool into two logical views.
        parts = (entries[::2], entries[1::2]) if replicated and host_layers else (entries,)
        for part in parts:
            group.pool_views.append(
                PoolView(
                    pool_idx=pool_id,
                    pool_role=frozenset({str(role)}),
                    mapper_kind=MapperKind.REPLICATED if replicated else MapperKind.INDEXED,
                    num_kv_heads=None if replicated else 1,
                    buffer_entries=np.array(part, dtype=BUFFER_ENTRY_DTYPE),
                )
            )
    return KVCachePageTable(32, [group], [PhysicalPoolGroup(pools)])


@pytest.mark.parametrize("direction", ["dense", "scatter", "gather"])
def test_mla_handoff_covers_each_owner_once(direction: str) -> None:
    # Reorder the host rows so position within a view cannot identify the layer.
    src = _mla_table((70, 68, 69) if direction == "gather" else ())
    dst = _mla_table((70, 68, 69) if direction == "scatter" else ())
    sender, meta = _sender_and_meta(
        src, dst, [np.array([1, -1, 3])], [np.array([2, 1, 0])], prompt_len=65
    )
    registrar = sender._registrar
    peer = registrar.get_peer_rank_info("gen", 0)
    if direction == "dense":
        assert registrar.get_pool_mapping(peer) == {(0, 0): (0, 0), (0, 1): (0, 1)}
    else:
        with pytest.raises(ValueError, match="get_pool_pairs"):
            registrar.get_pool_mapping(peer)
    assert meta.expected_transfers == 1
    assert int(meta.sizes.sum()) == 2 * 32 * (63 * 656 + 44 * 132)

    # Independently address each native buffer. Consume the descriptors one
    # layer at a time even when the mapper merged contiguous runs.
    def addresses(table, block):
        result = {}
        group = table.layer_groups[0]
        global_ids = {layer.local_layer_id: layer.global_layer_id for layer in group.local_layers}
        for view in group.pool_views:
            pool = table.pool_groups[0].pools[view.pool_idx]
            base = pool.base_address + block * pool.slot_stride_bytes
            for layer, offset, size in view.buffer_entries:
                owner = (view.pool_role, global_ids[int(layer)])
                result[owner] = (base + int(offset), int(size), pool.memory_type)
        return result

    expected = {}
    for src_block, dst_block in ((1, 2), (3, 0)):
        destination = addresses(dst, dst_block)
        for owner, (ptr, size, medium) in addresses(src, src_block).items():
            expected[ptr] = (size, medium, destination[owner])
    assert len(expected) == 2 * (63 + 44)
    for group in meta.transfer_groups:
        for i in range(group.start, group.stop):
            origin = int(meta.src_ptrs[i])
            target = int(meta.dst_ptrs[i])
            remaining = int(meta.sizes[i])
            while remaining > 0:
                size, medium, dest = expected.pop(origin)
                assert group.src_memory_type == medium
                assert dest == (target, size, group.dst_memory_type)
                assert size <= remaining
                origin += size
                target += size
                remaining -= size
    assert not expected


@pytest.mark.parametrize(
    "defect", ["missing", "duplicate", "overlap", "overflow", "alias", "index", "size"]
)
def test_mla_rejects_unsafe_split_before_registration(defect: str) -> None:
    dense = _mla_table()
    split = _mla_table((68, 69, 70))
    views = split.layer_groups[0].pool_views
    host = views[-1]
    if defect == "missing":
        # Layer 68 remains in the index view, but its latent must also transfer.
        host.buffer_entries = host.buffer_entries[1:]
    elif defect == "duplicate":
        host.buffer_entries["local_layer_id"][0] = views[0].buffer_entries["local_layer_id"][0]
    elif defect == "overlap":
        host.buffer_entries["offset"][1] = 1
    elif defect == "overflow":
        host.buffer_entries["offset"][-1] += 1
    elif defect == "alias":
        pools = split.pool_groups[0].pools
        pools[2].base_address = pools[0].base_address
    elif defect == "size":
        host.buffer_entries["size"] = 655 * 32
    else:
        views[1].buffer_entries = views[1].buffer_entries[1:]
    for local, peer in ((dense, split), (split, dense)):
        reg = PeerRegistrar(_rank_info("self", local), KVRegionExtractorV1(local))
        with pytest.raises(ValueError, match="host MLA|Host MLA|replicated roles"):
            reg.register("peer", 0, _rank_info("peer", peer))
        with pytest.raises(KeyError):
            reg.get_peer_rank_info("peer", 0)


@pytest.mark.parametrize("source,destination", [(4, 0), (0, 4)])
def test_mla_handoff_rejects_invalid_slots(source: int, destination: int) -> None:
    with pytest.raises(ValueError, match="registered pool bounds"):
        _sender_and_meta(
            _mla_table(), _mla_table((68, 69, 70)), [np.array([source])], [np.array([destination])]
        )


def test_mla_missing_remote_host_registration_prevents_both_writes() -> None:
    sender, meta = _sender_and_meta(_mla_table(), _mla_table((68, 69, 70)))
    sender._enforce_physical_ownership = False
    sender._agent = Mock()
    sender._agent.check_remote_descs.side_effect = lambda _, desc: desc.type == MemoryType.VRAM
    request = sender._make_agent_request(meta, 3)
    with pytest.raises(transfer_mod._TransferNotSubmittedError):
        sender._submit_transfer(meta.task, 0, request)
    assert sender._agent.check_remote_descs.call_count == 2
    sender._agent.submit_transfer_requests.assert_not_called()
    assert isinstance(meta.task, transfer_mod.KVSendTask)
    assert meta.task.transferred_count == 0


def test_mla_replacement_refreshes_pairs_offsets_and_overlap() -> None:
    dense = _mla_table()
    reg = PeerRegistrar(_rank_info("ctx", dense), KVRegionExtractorV1(dense))
    first = _rank_info("gen", _mla_table((68, 69, 70)))
    reg.register("gen", 0, first)
    snapshot = reg.get_registered_pools("gen", 0)
    invalid = _mla_table((68, 69, 70))
    invalid.layer_groups[0].pool_views[-1].num_kv_heads = 2
    with pytest.raises(ValueError, match="geometry"):
        reg.register("gen", 0, _rank_info("gen", invalid))
    assert reg.get_registered_pools("gen", 0) is snapshot
    before = reg.get_kv_map(first, (0, 0), (0, 0))
    overlap = reg.get_peer_overlap(first, 0)
    replacement = _rank_info("gen", _mla_table())
    reg.register("gen", 0, replacement)
    assert snapshot.info is first and snapshot.extractor.page_table is first.page_table
    assert len(snapshot.pairs) == 4
    assert reg.get_pool_pairs(replacement) == (((0, 0), (0, 0)), ((0, 1), (0, 1)))
    assert reg.get_kv_map(replacement, (0, 0), (0, 0)) is not before
    assert reg.get_peer_overlap(replacement, 0) is not overlap
    assert reg.peer_extractor("gen", 0).page_table is replacement.page_table
    reg.unregister("gen", 0)
    with pytest.raises(KeyError):
        reg.peer_extractor("gen", 0)


@pytest.mark.parametrize("memory_type", ["VRAM", "DRAM"])
def test_pool_memory_type_roundtrip(memory_type: str) -> None:
    pool = PhysicalPool(0x1000, 64, 4, memory_type=memory_type)
    assert PhysicalPool.from_dict(pool.to_dict()) == pool
    old_payload = pool.to_dict()
    del old_payload["memory_type"]
    assert PhysicalPool.from_dict(old_payload).memory_type == "VRAM"
    with pytest.raises(ValueError, match="memory type"):
        PhysicalPool(0x1000, 64, 4, memory_type="invalid")


def test_dkv_page_table_uses_one_physical_page_per_target_buffer():
    manager = _manager(False)
    manager.dkv = SimpleNamespace(size=2, rank=0, tokens_per_block=64, life_cycles=(0,))
    manager.tokens_per_block = 64
    manager.impl.get_page_index_converter = Mock(return_value=SimpleNamespace(expansion=1))
    table = build_page_table_from_manager(manager)
    assert table.tokens_per_block == 64
    manager.dkv.life_cycles = ()
    with pytest.raises(ValueError, match="has no DKV page owner"):
        build_page_table_from_manager(manager)
    manager.dkv.life_cycles = (0,)
    manager.impl.get_page_index_converter.return_value = SimpleNamespace(expansion=2)
    with pytest.raises(ValueError, match="one physical page per slot"):
        build_page_table_from_manager(manager)


def test_v2_extracts_host_data_and_scales_beside_device_indexer() -> None:
    table = build_page_table_from_manager(_manager(True))
    assert [p.memory_type for p in table.pool_groups[0].pools] == ["DRAM", "DRAM", "VRAM"]
    assert table.has_host_pools
    assert not build_page_table_from_manager(_manager(False)).has_host_pools
    # Each pool's memory type is its native storage medium, not the layer config's.
    manager = _manager(True)
    manager.impl.init_config.layers[1].buffers[0].is_sparse = False
    table = build_page_table_from_manager(manager)
    assert [p.memory_type for p in table.pool_groups[0].pools] == ["DRAM", "DRAM", "VRAM"]


def test_registration_separates_memory_types_and_device_ids() -> None:
    table = build_page_table_from_manager(_manager(True))
    worker = SimpleNamespace(_rank_info=_rank_info("gen", table), _agent=Mock(), _registered_mem=[])
    transfer_mod.TransferWorker._register_kv_cache(worker)
    assert [d.type for d in worker._registered_mem] == ["VRAM", "DRAM"]
    for desc in worker._registered_mem:
        assert desc.descs == get_unique_pool_memory_descs(table, 3, desc.type)
        assert {entry[2] for entry in desc.descs} == ({0} if desc.type == "DRAM" else {3})
    assert sum(len(d.descs) for d in worker._registered_mem) == 3
    assert worker._agent.register_memory.call_count == 2


@pytest.mark.parametrize(
    "src_offload,dst_offload", [(False, False), (False, True), (True, False), (True, True)]
)
def test_receiver_dispatches_host_and_device_pool_requests(
    src_offload: bool, dst_offload: bool
) -> None:
    receiver = object.__new__(transfer_mod.Receiver)
    src = _rank_info("ctx", build_page_table_from_manager(_manager(src_offload)))
    dst = _rank_info("gen", build_page_table_from_manager(_manager(dst_offload)))
    receiver._registrar = SimpleNamespace(
        self_rank_info=dst,
        self_extractor=KVRegionExtractorV1(dst.page_table),
        get_peer_overlap=lambda *_: SimpleNamespace(ranks=[0]),
    )
    receiver._enforce_physical_ownership = False
    receiver._get_sender_info = Mock(return_value=src)
    receiver._get_session = Mock(
        return_value=Mock(
            _sender_endpoints=set(),
            _enforce_physical_ownership=False,
            _publication_lock=threading.Lock(),
        )
    )
    receiver._request_sender_data = Mock()
    task = SimpleNamespace(
        _params=DisaggregatedParams(ctx_dp_rank=0),
        _unique_rid=401,
        _perf_timer=None,
        _enforce_physical_ownership=False,
        slice_id=0,
    )
    req_info = transfer_mod.RecvReqInfo(1, "gen", 0, [np.array([0])], 401)
    receiver._build_recv_req_info = Mock(return_value=req_info)
    receiver.dispatch_task(task)
    assert task.expected_transfers == 1
    receiver._request_sender_data.assert_called_once_with(
        src.sender_endpoints[0], req_info.to_bytes(), task._kv_result_report_tokens[0]
    )


@pytest.mark.parametrize(
    "size, rank, cp, peer, slots, dst, pairs",
    [
        # Attention DP. The receiver masks two cached pages. The sender lacks the last page.
        (2, 1, 1, 0, [0, 1, 2], [-1, -1, 3, -1, 0, 2, 1, 0], [(2, 2)]),
        # Equal widths. Skip a cached page, a missing source and a missing destination.
        (2, 1, 2, 1, [0, 1, -1, 3], [-1, 2, 1, -1], [(1, 2)]),
        # Fan out. The receiver masks its first local page.
        (2, 0, 4, 0, [0, 1, 2], [-1, 3], [(2, 3)]),
        # Fan in. The first receiver page belongs to another sender.
        (4, 2, 2, 0, [2, 0], [0, 3, 1, 2], [(2, 3), (0, 2)]),
        (2, 1, 2, 1, [0], [], []),
    ],
)
def test_dkv_transfers_only_owned_uncached_pages(size, rank, cp, peer, slots, dst, pairs):
    table = build_page_table_from_manager(_manager(False))
    pages = max(1, (len(dst) - 1) * cp + peer + 1)
    _, meta = _sender_and_meta(
        table,
        table,
        src_blocks=[np.array(slots)],
        dst_blocks=[np.array(dst)],
        prompt_len=(pages - 1) * table.tokens_per_block + 1,
        dkv_size=size,
        dkv_rank=rank,
        cp_size=cp,
        cp_rank=peer,
    )
    assert meta.expected_transfers == cp
    assert sorted(zip(meta.src_ptrs, meta.dst_ptrs, meta.sizes, strict=True)) == sorted(
        (p.base_address + i * p.slot_bytes, p.base_address + j * p.slot_bytes, p.slot_bytes)
        for p in table.pool_groups[0].pools
        for i, j in pairs
    )


@pytest.mark.parametrize("cp", [1, 2])
def test_dkv_rejects_inconsistent_prompt_lengths(cp: int) -> None:
    table = build_page_table_from_manager(_manager(False))
    with pytest.raises(ValueError, match="same prompt"):
        _sender_and_meta(
            table, table, [np.array([0, 1])], [np.arange(2 // cp)], dkv_size=2, cp_size=cp
        )


@pytest.mark.parametrize(
    "offload,dkv", [(False, False), (True, False), (True, True), (False, True)]
)
def test_transfer_groups_keep_the_same_byte_ranges(offload: bool, dkv: bool) -> None:
    src = build_page_table_from_manager(_manager(False))
    dst = build_page_table_from_manager(_manager(offload))
    if dkv:
        # Consecutive slots and adjacent registrations must reach the agent separately.
        for table in (src, dst):
            pools = table.pool_groups[0].pools
            for left, right in zip(pools, pools[1:]):
                right.base_address = left.base_address + 2 * left.slot_bytes
                left.num_slots = 2
        sender, meta = _sender_and_meta(
            src, dst, [np.array([0, 1])], [np.array([0, 2, 1, 3])], dkv_size=2
        )
        if not offload:
            # Fabric copies also respect the size cap.
            cap = max(p.slot_bytes for p in src.pool_groups[0].pools)
            _, _, sizes = coalesce(meta.src_ptrs, meta.dst_ptrs, meta.sizes, cap)
            assert sizes.max() <= cap
            assert sizes.sum() == meta.sizes.sum()
    else:
        sender, meta = _sender_and_meta(src, dst)
    assert meta.expected_transfers == 1
    assert int(meta.sizes.sum()) == 2 * sum(p.slot_bytes for p in src.pool_groups[0].pools)
    assert {(g.src_memory_type, g.dst_memory_type) for g in meta.transfer_groups} == (
        {("VRAM", "DRAM"), ("VRAM", "VRAM")} if offload else {("VRAM", "VRAM")}
    )
    request = sender._make_agent_request(meta, 3)
    if offload:
        assert isinstance(request, transfer_mod._TransferRequestGroup)
        requests = request.requests
    else:
        assert not isinstance(request, transfer_mod._TransferRequestGroup)
        requests = (request,)
    if dkv:
        # The Python agent returns tuples. The native agent returns MemoryDesc objects.
        for side in ("src_descs", "dst_descs"):
            copies = [
                desc[:2] if isinstance(desc, tuple) else (desc.addr, desc.len)
                for req in requests
                for desc in getattr(req, side).descs
            ]
            assert sorted(copies) == sorted(
                (p.base_address + i * p.slot_bytes, p.slot_bytes)
                for p in dst.pool_groups[0].pools
                for i in (0, 1)
            )
    assert len(requests) == (2 if offload else 1)
    assert {r.src_descs.type for r in requests} == {MemoryType.VRAM}
    assert {r.dst_descs.type for r in requests} == (
        {MemoryType.DRAM, MemoryType.VRAM} if offload else {MemoryType.VRAM}
    )


@pytest.mark.parametrize("outcome", ["success", "wait_failure", "submission_failure"])
def test_grouped_submission_retains_every_handle_until_settled(outcome: str) -> None:
    sender, meta = _sender_and_meta(
        build_page_table_from_manager(_manager(False)),
        build_page_table_from_manager(_manager(True)),
    )
    request = sender._make_agent_request(meta, 3)
    first = Mock(wait=Mock(return_value=True), is_completed=Mock(return_value=True))
    second = Mock(
        wait=Mock(return_value=outcome == "success"),
        is_completed=Mock(return_value=outcome == "success"),
    )
    first.last_status_str.return_value = "DONE"
    second.last_status_str.return_value = "ERROR"
    sender._agent = Mock()
    sender._agent.submit_transfer_requests.side_effect = [
        first,
        RuntimeError("second submission failed") if outcome == "submission_failure" else second,
    ]
    task = meta.task
    assert isinstance(task, transfer_mod.SendTaskBase)
    assert task.begin_physical_operation(0)
    completed, _ = sender._submit_transfer(task, 0, request)
    assert completed == (outcome == "success")
    if completed:
        assert task.resources_drained
        first.wait.assert_called_once()
        second.wait.assert_called_once()
    else:
        operation = task._physical_operations[0]
        assert operation.request is request
        assert isinstance(operation.status, transfer_mod._TransferGroupStatus)
        assert operation.status.statuses[0] is first
        assert not task.poll_in_doubt_physical_operation(0)
        assert not task.resources_drained
        second.is_completed.return_value = True
        assert task.poll_in_doubt_physical_operation(0) == (outcome == "wait_failure")


@pytest.mark.parametrize("enforce_ownership", [False, True])
def test_one_logical_completion_after_all_grouped_writes(enforce_ownership: bool) -> None:
    sender, meta = _sender_and_meta(
        build_page_table_from_manager(_manager(False)),
        build_page_table_from_manager(_manager(True)),
    )
    task = meta.task
    assert isinstance(task, transfer_mod.KVSendTask)
    sender._enforce_physical_ownership = enforce_ownership
    sender._sessions_lock = threading.Lock()
    session = SimpleNamespace(
        kv_tasks=[task], lock=threading.Lock(), status=SessionStatus.READY, set_exception=Mock()
    )
    sender._sessions = {401: session}
    sender._device_id = 3
    sender._instance_rank = 0
    dealer = Mock()
    sender._get_result_dealer = Mock(return_value=dealer)

    def wait() -> bool:
        assert task.transferred_count == 0
        dealer.send.assert_not_called()
        if enforce_ownership:
            assert not task.resources_drained
        return True

    sender._agent = Mock()
    sender._agent.submit_transfer_requests.side_effect = [Mock(wait=wait), Mock(wait=wait)]
    if enforce_ownership:
        assert task.begin_physical_operation(0)
    sender._deliver_kv_to_agent(meta)
    assert task.transferred_count == 1
    assert task.resources_drained
    assert task.is_done
    dealer.send.assert_called_once()


@pytest.mark.parametrize("bounce_enabled", [False, True])
def test_unowned_grouped_submission_stays_serial_and_stops_on_first_failure(
    bounce_enabled: bool,
) -> None:
    sender, meta = _sender_and_meta(
        build_page_table_from_manager(_manager(False)),
        build_page_table_from_manager(_manager(True)),
    )
    sender._enforce_physical_ownership = False
    request = sender._make_agent_request(meta, 3)

    # On success, members submit and wait strictly in serial order.
    events: list[str] = []

    def make_status(label: str, ok: bool, drained: bool = True) -> Mock:
        def _wait() -> bool:
            events.append(f"wait:{label}")
            return ok

        status = Mock(
            wait=Mock(side_effect=_wait),
            wait_for_bounce_scatter_drain=Mock(return_value=drained),
        )
        status.last_status_str.return_value = f"err-{label}"
        return status

    ok_vram = make_status("vram", True)
    ok_dram = make_status("dram", True)

    def submit_ok(_req):
        idx = sender._agent.submit_transfer_requests.call_count
        events.append(f"submit:{idx}")
        return ok_vram if idx == 1 else ok_dram

    sender._agent = Mock(
        submit_transfer_requests=Mock(side_effect=submit_ok), bounce_enabled=bounce_enabled
    )
    sender._agent.check_remote_descs.return_value = True
    assert sender._submit_transfer(meta.task, 0, request) == (True, None)
    assert events == ["submit:1", "wait:vram", "submit:2", "wait:dram"]

    # On a retired first-member failure, the second member must never be posted.
    events.clear()
    failed_vram = make_status("vram", ok=False, drained=True)
    unposted_dram = make_status("dram", ok=True, drained=True)
    sender._agent = Mock(
        submit_transfer_requests=Mock(side_effect=[failed_vram, unposted_dram]),
        bounce_enabled=bounce_enabled,
    )
    sender._agent.check_remote_descs.return_value = True
    assert sender._submit_transfer(meta.task, 0, request) == (False, "err-vram")
    assert sender._agent.submit_transfer_requests.call_count == 1
    failed_vram.wait.assert_called_once()
    unposted_dram.wait.assert_not_called()
    assert meta.task._native_inflight == 0

    if bounce_enabled:
        # An undrained bounce failure raises _DestinationDrainUnproven without posting member 1.
        undrained_vram = make_status("vram", ok=False, drained=False)
        sender._agent = Mock(
            submit_transfer_requests=Mock(side_effect=[undrained_vram, unposted_dram]),
            bounce_enabled=True,
        )
        sender._agent.check_remote_descs.return_value = True
        with pytest.raises(transfer_mod._DestinationDrainUnproven, match="err-vram") as exc_info:
            sender._submit_transfer(meta.task, 0, request)
        assert exc_info.value.status is undrained_vram
        assert sender._agent.submit_transfer_requests.call_count == 1
        assert meta.task._native_inflight == 0

    # Partial-group member 1: certified refusal delivers 0-byte FAILED_QUIESCED and retires
    # writer; ambiguous RuntimeError re-raises without sending a result or retiring writer.
    sender._device_id, sender._instance_rank, sender._fabric = 3, 0, None
    sender.setup_session, sender._get_req_info = Mock(), Mock(return_value={})
    for second_err, certified in (
        (TransferRequestCreationError("createXferReq"), True),
        (RuntimeError("ambiguous post failure"), False),
    ):
        _, meta_p = _sender_and_meta(
            build_page_table_from_manager(_manager(False)),
            build_page_table_from_manager(_manager(True)),
        )
        meta_p.requires_destination_drain, meta_p.kv_result_report_token = True, b"tok"
        dealer = Mock()
        sender._get_result_dealer = Mock(return_value=dealer)
        params = DisaggregatedParams(disagg_request_id=meta_p.unique_rid)
        sess = transfer_mod.TxSession(meta_p.unique_rid, params, sender, prompt_embeds_digest=None)
        sess.kv_tasks.append(meta_p.task)
        sender._sessions = {meta_p.unique_rid: sess}
        sender._agent = Mock(
            submit_transfer_requests=Mock(side_effect=[make_status("vram", True), second_err]),
            bounce_enabled=bounce_enabled,
        )
        sender._agent.check_remote_descs.return_value = True
        if certified:
            sender._deliver_kv_to_agent(meta_p)
            _, _, _, _, code, xfer_size = transfer_mod._KV_RESULT_FRAME.unpack(
                dealer.send.call_args.args[0][1]
            )
            assert (code, xfer_size) == (
                transfer_mod._AGENT_RESULT_CODE[transfer_mod.AgentResult.FAILED_QUIESCED],
                0,
            )
            assert sess._kv_writing_peer_ranks == set() and sess._kv_settled_peer_ranks == {0}
            assert meta_p.task._native_inflight == 0
        else:
            with pytest.raises(RuntimeError, match="ambiguous post failure"):
                sender._deliver_kv_to_agent(meta_p)
            dealer.send.assert_not_called()
            assert sess._kv_writing_peer_ranks == {0} and sess._kv_settled_peer_ranks == set()


def _dep_rank_info(
    name: str,
    page_table: KVCachePageTable,
    *,
    tp_size: int,
    dp_size: int,
    rank: int,
    element_bytes: int = 1,
    dims_per_head: int = 512,
    kv_heads_per_rank: int = 1,
) -> RankInfo:
    return RankInfo(
        instance_name=name,
        instance_rank=rank,
        tp_size=tp_size,
        tp_rank=rank,
        dp_size=dp_size,
        dp_rank=rank,
        pp_size=1,
        pp_rank=0,
        layer_num_per_pp=[
            len(
                {
                    layer.global_layer_id
                    for group in page_table.layer_groups
                    for layer in group.local_layers
                }
            )
        ],
        sender_endpoints=[f"tcp://{name}-sender-{i}" for i in range(tp_size)],
        self_endpoint=f"tcp://{name}-self-{rank}",
        transfer_engine_info=b"",
        device_id=rank % 4,
        attention=AttentionInfo(
            kv_heads_per_rank,
            page_table.tokens_per_block,
            dims_per_head,
            element_bytes,
            True,
            True,
        ),
        page_table=page_table,
    )


def _split_index_key_mla_table(*, host_layers: tuple[int, ...] = ()) -> KVCachePageTable:
    """Build a split-INDEX_KEY MLA layout for dense-CTX to sparse-GEN tests.

    Dense CTX splits INDEX_KEY across 35 owner layers and 9 sharer layers
    (2 views over Pool 1), while sparse GEN keeps 1 INDEX_KEY view (44 layers)
    and splits KEY across VRAM and DRAM pools.
    """
    sharers = set(range(39, 72, 4))
    owners = [i for i in range(72) if i not in sharers and i not in host_layers]
    index = [i for i in range(72) if i < 17 or (i - 17) % 4 >= 2]
    local_ids = list(range(72))
    group = AttentionLayerGroup(
        pool_group_idx=0,
        local_layers=[LocalLayer(lid, gid) for gid, lid in enumerate(local_ids)],
        kv_head_num_per_rank=1,
    )
    pools = []
    for pool_id, (layers, width, role) in enumerate(
        ((owners, 656, Role.KEY), (index, 132, Role.INDEX_KEY), (host_layers, 656, Role.KEY))
    ):
        if not layers:
            continue
        size = width * 32
        pools.append(
            PhysicalPool(
                base_address=(pool_id + 1) << 28,
                slot_bytes=len(layers) * size,
                slot_stride_bytes=len(layers) * size,
                num_slots=8,
                memory_type="DRAM" if pool_id == 2 else "VRAM",
            )
        )
        replicated = role == Role.INDEX_KEY
        entries = [(local_ids[layer], i * size, size) for i, layer in enumerate(layers)]
        if replicated and not host_layers:
            # Dense CTX partitions INDEX_KEY by head count: 35 owners (1 head) + 9 sharers (0 heads).
            owner_entries = [e for e, layer in zip(entries, layers) if layer not in sharers]
            sharer_entries = [e for e, layer in zip(entries, layers) if layer in sharers]
            assert len(owner_entries) == 35 and len(sharer_entries) == 9
            parts: tuple[Any, ...] = (owner_entries, sharer_entries)
        else:
            parts = (entries,)
        for part in parts:
            group.pool_views.append(
                PoolView(
                    pool_idx=pool_id,
                    pool_role=frozenset({str(role)}),
                    mapper_kind=MapperKind.REPLICATED if replicated else MapperKind.INDEXED,
                    num_kv_heads=None if replicated else 1,
                    buffer_entries=np.array(part, dtype=BUFFER_ENTRY_DTYPE),
                )
            )
    return KVCachePageTable(32, [group], [PhysicalPoolGroup(pools)])


def test_dep4_dense_ctx_to_dep8_sparse_gen_split_index_key_handoff() -> None:
    ctx_table = _split_index_key_mla_table()
    gen_table = _split_index_key_mla_table(host_layers=(68, 69, 70))
    assert len(ctx_table.layer_groups[0].pool_views) == 3
    assert len(gen_table.layer_groups[0].pool_views) == 3

    ctx_ri = _dep_rank_info("ctx", ctx_table, tp_size=4, dp_size=4, rank=2)
    gen_ri = RankInfo.from_bytes(
        _dep_rank_info("gen", gen_table, tp_size=8, dp_size=8, rank=5).to_bytes()
    )
    sender = object.__new__(transfer_mod.Sender)
    sender._registrar = PeerRegistrar(ctx_ri, KVRegionExtractorV1(ctx_table))
    sender._registrar.register("gen", 5, gen_ri)

    overlap = sender._registrar.get_peer_overlap(gen_ri, gen_ri.dp_rank)
    assert overlap.overlap_tp_size == 1
    assert overlap.ranks == [5]
    pairs = sender._registrar.get_pool_pairs(gen_ri)
    assert pairs == (
        ((0, 0), (0, 0)),
        ((0, 0), (0, 2)),
        ((0, 1), (0, 1)),
        ((0, 2), (0, 1)),
    )

    src_blocks = [np.array([1, 4], dtype=np.int64)]
    dst_blocks = [np.array([6, 2], dtype=np.int64)]
    chunk = Chunk(src_blocks, [ctx_table.layer_groups[0].kind], TokenRange(0, 64), True)
    task = transfer_mod.KVSendTask(chunk, DisaggregatedParams(disagg_request_id=901), 0, 64)
    task._unique_rid = 901
    req_info = transfer_mod.RecvReqInfo(1, "gen", 5, dst_blocks, 901)
    meta = sender._build_kv_write_meta(task, req_info)
    assert meta.expected_transfers == 1
    assert int(meta.sizes.sum()) == 2 * 32 * (63 * 656 + 44 * 132)
    assert [(g.src_memory_type, g.dst_memory_type) for g in meta.transfer_groups] == [
        ("VRAM", "VRAM"),
        ("VRAM", "DRAM"),
    ]


def test_rejected_replacement_preserves_live_layout_and_aux_cache_uses_tuple_keys() -> None:
    dense = _mla_table()
    reg = PeerRegistrar(_rank_info("ctx", dense), KVRegionExtractorV1(dense))
    first = _rank_info("gen", _mla_table((68, 69, 70)))
    reg.register("gen", 0, first)
    live_snapshot = reg.get_registered_pools("gen", 0)
    live_layout = reg._layouts["gen", 0]
    live_mapper = reg.get_kv_map(first, (0, 0), (0, 0), layout=live_snapshot.layout)
    live_overlap = reg.get_peer_overlap(first, 0, layout=live_snapshot.layout)

    # Reject a malformed replacement R2 after get_pool_pairs has been exercised; R1's
    # RegisteredPools and _layouts entry must remain intact.
    bad_table = _mla_table((68, 69, 70))
    bad_table.layer_groups[0].pool_views[-1].num_kv_heads = 2
    rejected = _rank_info("gen", bad_table)
    with pytest.raises(ValueError, match="geometry"):
        reg.register("gen", 0, rejected)

    assert reg.get_registered_pools("gen", 0) is live_snapshot
    assert reg._layouts["gen", 0] is live_layout
    assert live_layout.info is first
    assert reg.get_kv_map(first, (0, 0), (0, 0)) is live_mapper
    assert reg.get_peer_overlap(first, 0) is live_overlap

    # Replacing with a valid R3 does not break an in-flight worker still holding R1's snapshot.
    replacement = _rank_info("gen", _mla_table())
    reg.register("gen", 0, replacement)
    assert reg._layouts["gen", 0].info is replacement
    assert reg.get_kv_map(first, (0, 0), (0, 0), layout=live_snapshot.layout) is live_mapper
    assert reg.get_peer_overlap(first, 0, layout=live_snapshot.layout) is live_overlap
    assert reg._layouts["gen", 0].info is replacement

    # Aux transfer layout cache must distinguish ('gen1', 0) from ('gen', 10).
    aux_a: Any = Mock()
    aux_b: Any = Mock()
    reg.cache_aux_transfer_layout("gen1", 0, aux_a)
    reg.cache_aux_transfer_layout("gen", 10, aux_b)
    assert reg.get_aux_transfer_layout("gen1", 0) is aux_a
    assert reg.get_aux_transfer_layout("gen", 10) is aux_b


@pytest.mark.parametrize("defect", ["int64_boundary", "zero_slot_bytes", "unreferenced_dram"])
def test_mla_owners_strict_extent_and_dram_pool_guards(defect: str) -> None:
    dense = _mla_table()
    split = _mla_table((68, 69, 70))
    pools = split.pool_groups[0].pools
    if defect == "int64_boundary":
        # Exact 1 << 63 upper bound overflows signed int64 and must be rejected.
        pools[2].base_address = (1 << 63) - pools[2].num_slots * pools[2].slot_stride_bytes
    elif defect == "zero_slot_bytes":
        pools[2].slot_bytes = 0
    else:
        # Unreferenced DRAM pool added to dense table flips has_host_pools without any view.
        split = _mla_table()
        split.pool_groups[0].pools.append(
            PhysicalPool(base_address=0x50000000, slot_bytes=4096, num_slots=4, memory_type="DRAM")
        )
    reg = PeerRegistrar(_rank_info("ctx", dense), KVRegionExtractorV1(dense))
    with pytest.raises(ValueError, match="host MLA|Host MLA"):
        reg.register("gen", 0, _rank_info("gen", split))


@pytest.mark.parametrize("mismatch", ["element_bytes", "dims_per_head"])
def test_receiver_rejects_mismatched_mla_attention_before_registration(
    monkeypatch: pytest.MonkeyPatch, mismatch: str
) -> None:
    ctx_table = _split_index_key_mla_table()
    gen_table = _split_index_key_mla_table(host_layers=(68, 69, 70))
    gen_ri = _dep_rank_info("gen", gen_table, tp_size=8, dp_size=8, rank=0)
    bad_ctx_ri = _dep_rank_info(
        "ctx",
        ctx_table,
        tp_size=4,
        dp_size=4,
        rank=0,
        element_bytes=2 if mismatch == "element_bytes" else 1,
        dims_per_head=256 if mismatch == "dims_per_head" else 512,
    )

    # _match_host_mla also directly rejects the mismatch independently of AttentionPolicy.
    reg = PeerRegistrar(gen_ri, KVRegionExtractorV1(gen_table))
    with pytest.raises(ValueError, match="element_bytes|dims_per_head"):
        reg._match_host_mla(bad_ctx_ri, gen_table, ctx_table)

    messenger = Mock()
    messenger.receive.return_value = [bad_ctx_ri.to_bytes()]
    monkeypatch.setattr(transfer_mod, "ZMQMessenger", Mock(return_value=messenger))
    receiver = object.__new__(transfer_mod.Receiver)
    receiver._registrar = reg
    receiver._incompatible_peers = {}
    receiver._sender_ep_instance_map = {}
    receiver._registrations = {}
    receiver._dealers = {}
    receiver._rank_info_timeout_s = 60.0
    receiver._rank_info_auth_key = None
    receiver._sessions_lock = threading.Lock()
    receiver._get_or_connect_dealer = Mock()

    params = DisaggregatedParams(ctx_info_endpoint="tcp://bad-ctx", ctx_dp_rank=0)
    with pytest.raises(transfer_mod.PeerIncompatibleError, match="incompatible"):
        receiver._get_sender_info(params)
    assert "tcp://bad-ctx" in receiver._incompatible_peers
    receiver._get_or_connect_dealer.assert_not_called()


def test_direct_transfer_partial_group_failure_preserves_disconnect_backoff() -> None:
    def _make_direct_sender(disconnect_failures: dict[str, int]) -> transfer_mod.Sender:
        sender = object.__new__(transfer_mod.Sender)
        sender.__dict__.update(
            _agent=Mock(),
            _agent_failed=False,
            _agent_generation=0,
            _context_first_ownership=False,
            _enforce_physical_ownership=False,
            _admission_lock=threading.Lock(),
            _agent_operation_gate=transfer_mod._AgentOperationGate(),
            _recovery_fatal_callback=Mock(),
            _retirement_timeout_s=1.0,
            _recover_agent=Mock(),
            _loaded_remote_agents_lock=threading.Lock(),
            _loaded_remote_agents={"gen0"},
            _remote_agent_descriptors={"gen0": b"peer"},
            _deferred_remote_agents={},
            _peer_transfer_counts={},
            _peer_disconnect_failures=dict(disconnect_failures),
            _unreleased_statuses=[],
            _shutdown_requested=False,
        )
        sender._agent.check_remote_descs.return_value = True
        return sender

    group = transfer_mod._TransferRequestGroup(
        (
            SimpleNamespace(
                op=transfer_mod.TransferOp.WRITE, remote_name="gen0", dst_descs=object()
            ),
            SimpleNamespace(
                op=transfer_mod.TransferOp.WRITE, remote_name="gen0", dst_descs=object()
            ),
        )
    )

    # Member 0 (VRAM->VRAM) succeeds, then member 1 (VRAM->DRAM) fails with a retired
    # non-disconnect error: execution is serial and gen0's disconnect backoff is not cleared.
    sender = _make_direct_sender({"gen0": 2})
    events: list[str] = []

    def _wait_ok(**_kwargs) -> bool:
        events.append("wait:1")
        return True

    def _wait_err(**_kwargs) -> bool:
        events.append("wait:2")
        return False

    ok_status = Mock(
        in_progress=False,
        wait=Mock(side_effect=_wait_ok),
        release=Mock(return_value=True),
    )
    backend_err = Mock(
        in_progress=False,
        wait=Mock(side_effect=_wait_err),
        release=Mock(return_value=True),
        last_status_str=Mock(return_value="NIXL_ERR_BACKEND"),
    )

    def submit(_request):
        idx = sender._agent.submit_transfer_requests.call_count
        events.append(f"submit:{idx}")
        if idx == 1:
            return ok_status
        ok_status.wait.assert_called_once()
        return backend_err

    sender._agent.submit_transfer_requests.side_effect = submit
    task = transfer_mod.SendTaskBase(DisaggregatedParams(disagg_request_id=701))
    assert sender._submit_transfer(task, 0, group, agent_generation=0) == (
        False,
        "NIXL_ERR_BACKEND",
    )
    assert events == ["submit:1", "wait:1", "submit:2", "wait:2"]
    assert sender._peer_disconnect_failures == {"gen0": 2}

    # Member 0 fails with a retired REMOTE_DISCONNECT: member 1 is never posted,
    # agent recovery is not triggered, and disconnect backoff is recorded.
    sender2 = _make_direct_sender({})
    recover_agent = Mock()
    sender2._recover_agent = recover_agent
    disconnect_err = Mock(
        in_progress=False,
        wait=Mock(return_value=False),
        release=Mock(return_value=True),
        last_status_str=Mock(return_value="NIXL_ERR_REMOTE_DISCONNECT"),
    )
    sender2._agent.submit_transfer_requests.side_effect = [disconnect_err, Mock()]
    task2 = transfer_mod.SendTaskBase(DisaggregatedParams(disagg_request_id=702))
    assert sender2._submit_transfer(task2, 0, group, agent_generation=0) == (
        False,
        "NIXL_ERR_REMOTE_DISCONNECT",
    )
    assert sender2._agent.submit_transfer_requests.call_count == 1
    assert sender2._agent_failed is False
    recover_agent.assert_not_called()
    assert "gen0" in sender2._deferred_remote_agents
    assert sender2._peer_disconnect_failures.get("gen0", 0) >= 1


def test_direct_transfer_group_shares_single_retirement_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _make_sender(timeout_s: float) -> transfer_mod.Sender:
        sender = object.__new__(transfer_mod.Sender)
        sender.__dict__.update(
            _agent=Mock(),
            _agent_failed=False,
            _agent_generation=0,
            _context_first_ownership=False,
            _enforce_physical_ownership=False,
            _admission_lock=threading.Lock(),
            _agent_operation_gate=transfer_mod._AgentOperationGate(),
            _recovery_fatal_callback=Mock(),
            _retirement_timeout_s=timeout_s,
            _recover_agent=Mock(),
            _loaded_remote_agents_lock=threading.Lock(),
            _loaded_remote_agents={"gen0"},
            _remote_agent_descriptors={"gen0": b"peer"},
            _deferred_remote_agents={},
            _peer_transfer_counts={},
            _peer_disconnect_failures={"gen0": 1},
            _unreleased_statuses=[],
            _shutdown_requested=False,
        )
        sender._agent.check_remote_descs.return_value = True
        return sender

    group = transfer_mod._TransferRequestGroup(
        (
            SimpleNamespace(
                op=transfer_mod.TransferOp.WRITE, remote_name="gen0", dst_descs=object()
            ),
            SimpleNamespace(
                op=transfer_mod.TransferOp.WRITE, remote_name="gen0", dst_descs=object()
            ),
        )
    )

    # on_submitted (0.25s) + member 0 wait (8.75s) + member 1 submit (0.375s) leave 0.625s of a 10s budget.
    now = [100.0]
    monkeypatch.setattr(transfer_mod.time, "monotonic", lambda: now[0])
    observed_timeouts: list[int] = []

    def on_submitted_0_25s() -> None:
        now[0] += 0.25

    def wait_8_75s(*, timeout_ms: int, stop_requested: Any) -> bool:
        observed_timeouts.append(timeout_ms)
        now[0] += 8.75
        return True

    def wait_remaining(*, timeout_ms: int, stop_requested: Any) -> bool:
        observed_timeouts.append(timeout_ms)
        now[0] += 0.25
        return True

    member0_status = Mock(in_progress=False, wait=wait_8_75s, release=Mock(return_value=True))
    member1_status = Mock(in_progress=False, wait=wait_remaining, release=Mock(return_value=True))
    submit_count = [0]

    def submit_with_delay(_member: Any) -> Mock:
        idx = submit_count[0]
        submit_count[0] += 1
        if idx == 0:
            return member0_status
        now[0] += 0.375
        return member1_status

    sender = _make_sender(10.0)
    sender._agent.submit_transfer_requests.side_effect = submit_with_delay
    task = transfer_mod.SendTaskBase(DisaggregatedParams(disagg_request_id=710))
    assert sender._submit_transfer(
        task, 0, group, on_submitted=on_submitted_0_25s, agent_generation=0
    ) == (True, None)
    assert observed_timeouts == [9750, 625]
    assert sender._peer_disconnect_failures == {}

    # Exhausting the 10s budget during member 1 submission polls once at timeout_ms=0 without
    # stop_requested; a still-active handle is retained and triggers agent teardown.
    now[0] = 150.0
    observed_timeouts.clear()

    def wait_9s(*, timeout_ms: int, stop_requested: Any) -> bool:
        observed_timeouts.append(timeout_ms)
        now[0] += 9.0
        return True

    posted_member0 = Mock(in_progress=False, wait=wait_9s, release=Mock(return_value=True))
    posted_member1 = Mock(
        in_progress=True,
        wait=Mock(return_value=False),
        release=Mock(return_value=True),
        last_status_str=Mock(return_value="NIXL_IN_PROG"),
    )
    submit_count[0] = 0

    def submit_overrunning_deadline(_member: Any) -> Mock:
        idx = submit_count[0]
        submit_count[0] += 1
        if idx == 0:
            return posted_member0
        now[0] += 2.0
        return posted_member1

    sender_overrun = _make_sender(10.0)
    sender_overrun._agent.submit_transfer_requests.side_effect = submit_overrunning_deadline
    retired_handles: list[tuple[Any, int]] = []

    def retire_unreleased(gen: int, target: transfer_mod.Sender = sender_overrun) -> None:
        assert gen == 0
        for handle, queued_task, event in list(target._unreleased_statuses):
            retired_handles.append((handle, queued_task._native_inflight))
            with queued_task.lock:
                queued_task._native_inflight -= 1
            event.set()
        target._unreleased_statuses.clear()

    recover_agent = Mock(side_effect=retire_unreleased)
    sender_overrun._recover_agent = recover_agent
    task_overrun = transfer_mod.SendTaskBase(DisaggregatedParams(disagg_request_id=712))
    assert sender_overrun._submit_transfer(task_overrun, 0, group, agent_generation=0) == (
        False,
        "NIXL request awaits agent teardown",
    )
    assert observed_timeouts == [10000]
    assert sender_overrun._agent.submit_transfer_requests.call_count == 2
    posted_member1.wait.assert_called_once_with(timeout_ms=0)
    posted_member1.release.assert_not_called()
    recover_agent.assert_called_once_with(0)
    assert retired_handles == [(posted_member1, 1)]
    assert task_overrun._native_inflight == 0
    assert "gen0" in sender_overrun._deferred_remote_agents
    assert sender_overrun._peer_disconnect_failures == {"gen0": 2}

    # Exhausting the 10s budget on member 0 skips posting member 1 and fails the group.
    now[0] = 200.0
    observed_timeouts.clear()

    def wait_10s(*, timeout_ms: int, stop_requested: Any) -> bool:
        observed_timeouts.append(timeout_ms)
        now[0] += 10.0
        return True

    sender2 = _make_sender(10.0)
    sender2._agent.submit_transfer_requests.side_effect = [
        Mock(in_progress=False, wait=wait_10s, release=Mock(return_value=True)),
        Mock(),
    ]
    task2 = transfer_mod.SendTaskBase(DisaggregatedParams(disagg_request_id=711))
    ok, detail = sender2._submit_transfer(task2, 0, group, agent_generation=0)
    assert ok is False
    assert detail is not None and "timed out" in detail
    assert sender2._agent.submit_transfer_requests.call_count == 1
    assert observed_timeouts == [10000]
    assert sender2._peer_disconnect_failures == {"gen0": 1}

    def _arm_probe(target: transfer_mod.Sender) -> None:
        target._peer_instance_names = {"gen0": "gen", "other0": "other"}
        target._instance_disconnect_failures = {"gen": 1}
        target._deferred_remote_agents = {"gen0": (b"peer", 0.0)}
        target._loaded_remote_agents, target._remote_agent_descriptors["other0"] = {"other0"}, b"o"
        target._agent.load_remote_agent = Mock()
        target._recover_agent = Mock(side_effect=lambda gen, _t=target: retire_unreleased(gen, _t))

    def _timed_wait(dt: float, rv: bool):
        def _w(*, timeout_ms: int, stop_requested: Any) -> bool:
            now[0] += dt
            return rv

        return _w

    # Overdue member 0 zero-timeout poll: terminal disconnect, completed write, release failure.
    for kind, expect_detail, expect_rebuild, expect_fail in (
        ("disconnect", "NIXL_ERR_REMOTE_DISCONNECT", 0, {"gen0": 1}),
        ("ok", "timed out", 0, {}),
        ("bad_release", "NIXL request awaits agent teardown", 1, {"gen0": 1}),
    ):
        now[0] += 10.0
        st = Mock(
            in_progress=(kind == "disconnect"),
            release=Mock(return_value=(kind != "bad_release")),
            last_status_str=Mock(return_value="NIXL_ERR_REMOTE_DISCONNECT"),
        )
        st.wait.side_effect = lambda *, timeout_ms, _s=st, _k=kind: (
            (setattr(_s, "in_progress", False), False)[1] if _k == "disconnect" else True
        )
        s = _make_sender(10.0)
        _arm_probe(s) if kind == "bad_release" else setattr(s, "_peer_disconnect_failures", {})
        rec = Mock(side_effect=lambda gen, _t=s: retire_unreleased(gen, _t))
        s._recover_agent = rec
        s._agent.submit_transfer_requests.side_effect = lambda _m, _s=st: (
            now.__setitem__(0, now[0] + 11.0) or _s
        )
        t_od = transfer_mod.SendTaskBase(DisaggregatedParams(disagg_request_id=713))
        ok, d = s._submit_transfer(t_od, 0, group, agent_generation=0)
        assert not ok and d is not None and expect_detail in d
        assert s._agent.submit_transfer_requests.call_count == 1
        assert rec.call_count == expect_rebuild
        st.wait.assert_called_once_with(timeout_ms=0)
        st.release.assert_called_once()
        assert s._peer_disconnect_failures == expect_fail and not getattr(
            s, "_instance_probe_hold_until", {}
        )

    # Member 0 deadline expired during _admission_lock delay posts nothing and withdraws KV write.
    class _SlowLock:
        n = 0

        def __enter__(self) -> None:
            self.n += 1
            now[0] += 0.002 if self.n == 2 else 0.0

        def __exit__(self, *_exc: Any) -> None:
            pass

    for rid, mk_task in (
        (716, lambda p: transfer_mod.KVSendTask(Chunk([], [], TokenRange(0, 32), True), p, 0, 32)),
        (717, lambda p: transfer_mod.AuxSendTask(p, slot=0)),
    ):
        now[0] += 10.0
        s_late = _make_sender(0.001)
        rec_late = Mock()
        s_late._admission_lock, s_late.setup_session, s_late._recover_agent = (
            _SlowLock(),
            Mock(),
            rec_late,
        )
        params = DisaggregatedParams(disagg_request_id=rid)
        sess = transfer_mod.TxSession(rid, params, s_late, prompt_embeds_digest=None)
        t_late = mk_task(params)
        with pytest.raises(transfer_mod._TransferNotSubmittedError):
            s_late._submit_transfer(t_late, 0, group, agent_generation=0, session=sess)
        s_late._agent.submit_transfer_requests.assert_not_called()
        rec_late.assert_not_called()
        assert sess._kv_writing_peer_ranks == set() and t_late._native_inflight == 0

    # Multi-member probe (59s + 1s) charges full 60s (540s hold) for timeout and disconnect.
    for mode in ("timeout", "disconnect"):
        now[0] = 400.0
        sp = _make_sender(60.0)
        _arm_probe(sp)
        st_str = "NIXL_IN_PROG" if mode == "timeout" else "NIXL_ERR_REMOTE_DISCONNECT"
        sp._agent.submit_transfer_requests.side_effect = [
            Mock(in_progress=False, wait=_timed_wait(59.0, True), release=Mock(return_value=True)),
            Mock(
                in_progress=(mode == "timeout"),
                wait=_timed_wait(1.0, False),
                release=Mock(return_value=True),
                last_status_str=Mock(return_value=st_str),
            ),
        ]
        t_pr = transfer_mod.SendTaskBase(DisaggregatedParams(disagg_request_id=718))
        assert not sp._submit_transfer(t_pr, 0, group, agent_generation=0)[0]
        assert sp._instance_probe_hold_until["gen"] == pytest.approx(460.0 + 9.0 * 60.0)
        assert "other" not in sp._instance_probe_hold_until


def _host_mla_table(
    *,
    num_layers: int,
    split_host_layers: tuple[int, ...] = (),
    all_host_key: bool = False,
    sliding_window_size: int | None = None,
    num_slots: int = 4,
    host_num_slots: int | None = None,
) -> KVCachePageTable:
    """Build a single-group MLA page table with optional 1:1 or split host KEY pool."""
    key_bytes = 512 * 32
    idx_bytes = 128 * 32
    host_set = set(split_host_layers)
    local_layers = [LocalLayer(local_layer_id=i, global_layer_id=i) for i in range(num_layers)]
    pools: list[PhysicalPool] = []
    views: list[PoolView] = []

    if split_host_layers:
        vram_layers = [i for i in range(num_layers) if i not in host_set]
        dram_layers = [i for i in range(num_layers) if i in host_set]
        pools.append(
            PhysicalPool(
                base_address=0x1000_0000,
                slot_bytes=len(vram_layers) * key_bytes,
                num_slots=num_slots,
                slot_stride_bytes=len(vram_layers) * key_bytes,
                memory_type="VRAM",
            )
        )
        pools.append(
            PhysicalPool(
                base_address=0x2000_0000,
                slot_bytes=len(dram_layers) * key_bytes,
                num_slots=num_slots if host_num_slots is None else host_num_slots,
                slot_stride_bytes=len(dram_layers) * key_bytes,
                memory_type="DRAM",
            )
        )
        views.append(
            PoolView(
                pool_idx=0,
                pool_role=frozenset({Role.KEY}),
                mapper_kind=MapperKind.INDEXED,
                bytes_per_layer=key_bytes,
                num_kv_heads=1,
                buffer_entries=np.array(
                    [(lid, i * key_bytes, key_bytes) for i, lid in enumerate(vram_layers)],
                    dtype=BUFFER_ENTRY_DTYPE,
                ),
            )
        )
        views.append(
            PoolView(
                pool_idx=1,
                pool_role=frozenset({Role.KEY}),
                mapper_kind=MapperKind.INDEXED,
                bytes_per_layer=key_bytes,
                num_kv_heads=1,
                buffer_entries=np.array(
                    [(lid, i * key_bytes, key_bytes) for i, lid in enumerate(dram_layers)],
                    dtype=BUFFER_ENTRY_DTYPE,
                ),
            )
        )
    else:
        pools.append(
            PhysicalPool(
                base_address=0x1000_0000 if not all_host_key else 0x2000_0000,
                slot_bytes=num_layers * key_bytes,
                num_slots=num_slots,
                slot_stride_bytes=num_layers * key_bytes,
                memory_type="DRAM" if all_host_key else "VRAM",
            )
        )
        views.append(
            PoolView(
                pool_idx=0,
                pool_role=frozenset({Role.KEY}),
                mapper_kind=MapperKind.INDEXED,
                bytes_per_layer=key_bytes,
                num_kv_heads=1,
                buffer_entries=np.array(
                    [(lid, lid * key_bytes, key_bytes) for lid in range(num_layers)],
                    dtype=BUFFER_ENTRY_DTYPE,
                ),
            )
        )

    idx_pool_idx = len(pools)
    pools.append(
        PhysicalPool(
            base_address=0x3000_0000,
            slot_bytes=num_layers * idx_bytes,
            num_slots=num_slots,
            slot_stride_bytes=num_layers * idx_bytes,
            memory_type="VRAM",
        )
    )
    views.append(
        PoolView(
            pool_idx=idx_pool_idx,
            pool_role=frozenset({Role.INDEX_KEY}),
            mapper_kind=MapperKind.REPLICATED,
            bytes_per_layer=idx_bytes,
            num_kv_heads=None,
            buffer_entries=np.array(
                [(lid, lid * idx_bytes, idx_bytes) for lid in range(num_layers)],
                dtype=BUFFER_ENTRY_DTYPE,
            ),
        )
    )
    return KVCachePageTable(
        tokens_per_block=32,
        layer_groups=[
            AttentionLayerGroup(
                pool_group_idx=0,
                kv_head_num_per_rank=1,
                sliding_window_size=sliding_window_size,
                local_layers=local_layers,
                pool_views=views,
            )
        ],
        pool_groups=[PhysicalPoolGroup(pools=pools)],
    )


def _mla_rank(name: str, table: KVCachePageTable) -> RankInfo:
    return RankInfo(
        instance_name=name,
        instance_rank=0,
        tp_size=1,
        tp_rank=0,
        pp_size=1,
        pp_rank=0,
        layer_num_per_pp=[len(table.layer_groups[0].local_layers)],
        sender_endpoints=[],
        self_endpoint=f"tcp://{name}-0",
        transfer_engine_info=b"engine",
        attention=AttentionInfo(
            kv_heads_per_rank=1,
            tokens_per_block=32,
            dims_per_head=512,
            element_bytes=1,
            enable_attention_dp=False,
            is_mla=True,
        ),
        page_table=table,
    )


def test_host_mla_folded_mtp_surplus_context_layers_directional_both_endpoints() -> None:
    ctx_3 = _host_mla_table(num_layers=3)
    gen_2_1to1 = _host_mla_table(num_layers=2, all_host_key=True)
    ctx_ri = _mla_rank("ctx", ctx_3)
    gen_ri = _mla_rank("gen", gen_2_1to1)

    # 1:1 with surplus folded-MTP context layer succeeds at both endpoints.
    ctx_reg = PeerRegistrar(ctx_ri, KVRegionExtractorV1(ctx_3))
    ctx_reg.register("gen", 0, gen_ri)
    assert ctx_reg.get_pool_pairs(gen_ri) == (((0, 0), (0, 0)), ((0, 1), (0, 1)))

    gen_reg = PeerRegistrar(gen_ri, KVRegionExtractorV1(gen_2_1to1))
    preflight = gen_reg.validate_peer_preflight(ctx_ri)
    assert preflight.pairs == (((0, 0), (0, 0)), ((0, 1), (0, 1)))

    # Surplus generation layer (2-layer CTX -> 3-layer GEN) is rejected at both endpoints.
    ctx_2 = _host_mla_table(num_layers=2)
    gen_3_1to1 = _host_mla_table(num_layers=3, all_host_key=True)
    ctx_2_ri = _mla_rank("ctx", ctx_2)
    gen_3_ri = _mla_rank("gen", gen_3_1to1)
    with pytest.raises(ValueError, match="missing on context"):
        PeerRegistrar(ctx_2_ri, KVRegionExtractorV1(ctx_2)).register("gen", 0, gen_3_ri)
    with pytest.raises(ValueError, match="missing on context"):
        PeerRegistrar(gen_3_ri, KVRegionExtractorV1(gen_3_1to1)).validate_peer_preflight(ctx_2_ri)

    # True split still requires exact role/layer coverage at both endpoints.
    gen_2_split = _host_mla_table(num_layers=2, split_host_layers=(1,))
    gen_2_split_ri = _mla_rank("gen", gen_2_split)
    with pytest.raises(ValueError, match="exact role/layer coverage"):
        PeerRegistrar(ctx_ri, KVRegionExtractorV1(ctx_3)).register("gen", 0, gen_2_split_ri)
    with pytest.raises(ValueError, match="exact role/layer coverage"):
        PeerRegistrar(gen_2_split_ri, KVRegionExtractorV1(gen_2_split)).validate_peer_preflight(
            ctx_ri
        )

    # Separate-view surplus layer: admitted with full CTX retention, rejected with finite CTX SWA.
    for sw in (None, 64):
        t = _host_mla_table(num_layers=3, split_host_layers=(2,), sliding_window_size=sw)
        t.pool_groups[0].pools[1].memory_type = "VRAM"
        ri_sep = _mla_rank("ctx", t)
        reg_c = PeerRegistrar(ri_sep, KVRegionExtractorV1(t))
        reg_g = PeerRegistrar(gen_ri, KVRegionExtractorV1(gen_2_1to1))
        if sw is None:
            reg_c.register("gen", 0, gen_ri)
            assert reg_c.get_pool_pairs(gen_ri) == (((0, 0), (0, 0)), ((0, 2), (0, 1)))
            assert reg_g.validate_peer_preflight(ri_sep).pairs == (
                ((0, 0), (0, 0)),
                ((0, 1), (0, 2)),
            )
        else:
            with pytest.raises(ValueError, match="full KV retention"):
                reg_c.register("gen", 0, gen_ri)
            with pytest.raises(ValueError, match="full KV retention"):
                reg_g.validate_peer_preflight(ri_sep)


def test_host_mla_split_requires_full_context_retention_both_endpoints() -> None:
    ctx_swa = _host_mla_table(num_layers=2, sliding_window_size=64)
    gen_split_full = _host_mla_table(num_layers=2, split_host_layers=(1,), sliding_window_size=None)
    ctx_swa_ri = _mla_rank("ctx", ctx_swa)
    gen_split_full_ri = _mla_rank("gen", gen_split_full)

    # Finite-window context on a true split is rejected on both sender and receiver.
    with pytest.raises(ValueError, match="full KV retention"):
        PeerRegistrar(ctx_swa_ri, KVRegionExtractorV1(ctx_swa)).register(
            "gen", 0, gen_split_full_ri
        )
    with pytest.raises(ValueError, match="full KV retention"):
        PeerRegistrar(
            gen_split_full_ri, KVRegionExtractorV1(gen_split_full)
        ).validate_peer_preflight(ctx_swa_ri)

    # Full-retention context to finite-window split generation is admitted on both endpoints.
    ctx_full = _host_mla_table(num_layers=2, sliding_window_size=None)
    gen_split_swa = _host_mla_table(num_layers=2, split_host_layers=(1,), sliding_window_size=64)
    ctx_full_ri = _mla_rank("ctx", ctx_full)
    gen_split_swa_ri = _mla_rank("gen", gen_split_swa)
    ctx_reg = PeerRegistrar(ctx_full_ri, KVRegionExtractorV1(ctx_full))
    ctx_reg.register("gen", 0, gen_split_swa_ri)
    gen_reg = PeerRegistrar(gen_split_swa_ri, KVRegionExtractorV1(gen_split_swa))
    gen_reg.validate_peer_preflight(ctx_full_ri)

    # One-to-one behavior is unchanged when context has a finite window.
    gen_1to1 = _host_mla_table(num_layers=2, all_host_key=True, sliding_window_size=64)
    gen_1to1_ri = _mla_rank("gen", gen_1to1)
    PeerRegistrar(ctx_swa_ri, KVRegionExtractorV1(ctx_swa)).register("gen", 0, gen_1to1_ri)
    PeerRegistrar(gen_1to1_ri, KVRegionExtractorV1(gen_1to1)).validate_peer_preflight(ctx_swa_ri)


def test_receiver_preflight_does_not_leak_rejected_layout_and_refreshes_on_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx_table = _host_mla_table(num_layers=3)
    gen_table = _host_mla_table(num_layers=2, all_host_key=True)
    ctx_ri_v1 = _mla_rank("ctx", ctx_table)
    ctx_ri_v1.sender_endpoints = ["tcp://ctx-sender", "tcp://ctx-sender-1"]
    ctx_ri_v2 = _mla_rank("ctx", ctx_table)
    ctx_ri_v2.sender_endpoints = ["tcp://ctx-sender", "tcp://ctx-sender-1"]
    ctx_ri_v3 = _mla_rank("ctx", ctx_table)
    ctx_ri_v3.sender_endpoints = ["tcp://ctx-sender", "tcp://ctx-sender-1"]
    for ri in (ctx_ri_v1, ctx_ri_v2, ctx_ri_v3):
        ri.dp_size, ri.tp_size, ri.attention.enable_attention_dp = 2, 2, True
    gen_ri = _mla_rank("gen", gen_table)

    registrar = PeerRegistrar(gen_ri, KVRegionExtractorV1(gen_table))
    registrar.register("ctx", 0, _mla_rank("ctx", _host_mla_table(num_layers=2)))
    sender_layout = registrar._layouts[("ctx", 0)]
    receiver = object.__new__(transfer_mod.Receiver)
    receiver._registrar = registrar
    receiver._incompatible_peers = {}
    receiver._sender_ep_instance_map = {}
    receiver._registrations = {}
    receiver._dealers = {}
    receiver._rank_info_timeout_s = 5.0
    receiver._rank_info_auth_key = None
    receiver._sessions_lock = threading.Lock()
    receiver._local_agent_generation = lambda: 0
    receiver._ensure_fabric_export = lambda: None
    receiver._get_or_connect_dealer = Mock()
    receiver.__dict__.update(
        _sender_ep_layouts={},
        _sessions={},
        _request_sender_data=Mock(),
        _context_first_ownership=False,
        _context_first_incompatible_peers={},
        _enforce_physical_ownership=False,
    )

    replies = iter(
        [
            [transfer_mod.MessageType.REGISTER_RANK_INFO_ERROR],
            [transfer_mod.MessageType.REGISTER_RANK_INFO_ACK],
            [transfer_mod.MessageType.REGISTER_RANK_INFO_ACK],
            [transfer_mod.MessageType.REGISTER_RANK_INFO_ACK],
        ]
    )
    info_payloads = iter(
        [ctx_ri_v1.to_bytes(), ctx_ri_v1.to_bytes(), ctx_ri_v2.to_bytes(), ctx_ri_v3.to_bytes()]
    )

    class _FakeMessenger:
        def __init__(self, mode: str, endpoint: str) -> None:
            self.mode = mode
            self.endpoint = endpoint

        def send(self, _msg) -> None:
            pass

        def receive(self, timeout_ms: int | None = None):
            return [next(info_payloads)]

        def stop(self) -> None:
            pass

    monkeypatch.setattr(transfer_mod, "ZMQMessenger", _FakeMessenger)
    monkeypatch.setattr(
        transfer_mod,
        "receive_ready_replies",
        lambda dealers, **_kw: [(dealers[0].endpoint, next(replies))],
    )
    params = DisaggregatedParams(ctx_info_endpoint="tcp://ctx-info", ctx_dp_rank=0)

    # Sender rejects handshake: no stale candidate layout is leaked into registrar._layouts.
    with pytest.raises(transfer_mod.PeerIncompatibleError):
        receiver._get_sender_info(params)
    assert receiver._sender_ep_layouts == {} and registrar._layouts[("ctx", 0)] is sender_layout

    # Handshake succeeds: two aliases alternate dispatch_task (incl. ADP) without replacing sender state.
    receiver._incompatible_peers.clear()
    params_alias = DisaggregatedParams(ctx_info_endpoint="tcp://ctx-alias", ctx_dp_rank=0)
    params_adp = DisaggregatedParams(ctx_info_endpoint="tcp://ctx-info", ctx_dp_rank=None)
    first, alias = receiver._get_sender_info(params), receiver._get_sender_info(params_alias)
    fl, al = (
        receiver._sender_ep_layouts["tcp://ctx-info"],
        receiver._sender_ep_layouts["tcp://ctx-alias"],
    )
    assert fl.info is first and al.info is alias
    chunk = Chunk([np.array([0], dtype=np.int64)], [CacheKind.PAGED], TokenRange(0, 32), True)
    for rid, p in enumerate((params, params_alias, params, params_adp), start=800):
        receiver._sessions[rid] = SimpleNamespace(
            _enforce_physical_ownership=False,
            _publication_lock=threading.Lock(),
            mark_transferring=lambda _s: True,
            _sender_endpoints=set(),
        )
        dp = DisaggregatedParams(
            disagg_request_id=rid, ctx_info_endpoint=p.ctx_info_endpoint, ctx_dp_rank=p.ctx_dp_rank
        )
        t = transfer_mod.KVRecvTask(rid, chunk, 0, dp, aux_slot=None)
        receiver.dispatch_task(t)
        assert t.expected_transfers == 1
    assert set(fl.overlaps) == {0, 1} and set(al.overlaps) == {0}

    # Simulated recovery clears endpoint maps: held snapshot stays valid; next lookup re-handshakes.
    receiver._sender_ep_instance_map.clear()
    receiver._sender_ep_layouts.clear()
    assert registrar.get_peer_overlap(fl.info, 0, layout=fl).ranks == [0]
    second = receiver._get_sender_info(params)
    assert second is not first and receiver._sender_ep_layouts["tcp://ctx-info"].info is second
    assert registrar._layouts[("ctx", 0)] is sender_layout


def test_split_host_mla_build_kv_write_meta_reuses_paged_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx_table = _host_mla_table(num_layers=2, num_slots=8)
    gen_table = _host_mla_table(num_layers=2, split_host_layers=(1,), num_slots=8, host_num_slots=4)
    ctx_ri = _mla_rank("ctx", ctx_table)
    gen_ri = _mla_rank("gen", gen_table)
    registrar = PeerRegistrar(ctx_ri, KVRegionExtractorV1(ctx_table))
    registrar.register("gen", 0, gen_ri)

    sender = object.__new__(transfer_mod.Sender)
    sender._registrar = registrar
    sender._agent_generation = 0

    calls = 0
    real_paired = transfer_mod.Sender._paired_ordinals

    def counted_paired(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_paired(*args, **kwargs)

    monkeypatch.setattr(transfer_mod.Sender, "_paired_ordinals", staticmethod(counted_paired))

    # Three matched views all target layer-group pair (0, 0): projection runs once.
    task = transfer_mod.KVSendTask(
        Chunk(
            block_ids_per_layer_groups=[np.array([0, 2], dtype=np.int64)],
            kind_per_layer_group=[CacheKind.PAGED],
            token_range=TokenRange(0, 64),
            is_last=True,
        ),
        DisaggregatedParams(disagg_request_id=901),
        slice_id=0,
        prompt_len=64,
    )
    req_ok = transfer_mod.RecvReqInfo(
        sender_req_id=901,
        instance_name="gen",
        instance_rank=0,
        block_ids_per_layer_groups=[np.array([1, 3], dtype=np.int64)],
        unique_rid=901,
        slice_id=0,
    )
    meta = sender._build_kv_write_meta(task, req_ok)
    assert calls == 1
    assert meta.src_ptrs.size > 0

    # Pool-specific bounds are still checked for each pool (VRAM has 8 slots, DRAM has 4).
    req_oob_dram = transfer_mod.RecvReqInfo(
        sender_req_id=902,
        instance_name="gen",
        instance_rank=0,
        block_ids_per_layer_groups=[np.array([1, 5], dtype=np.int64)],
        unique_rid=902,
        slice_id=0,
    )
    with pytest.raises(ValueError, match="outside registered pool bounds"):
        sender._build_kv_write_meta(task, req_oob_dram)

    # Empty projection reuse, mixed-write VRAM OOB, and uncached resident-only (.max() skipped).
    def _req(rid: int, name: str, ids: np.ndarray) -> transfer_mod.RecvReqInfo:
        return transfer_mod.RecvReqInfo(rid, name, 0, [ids], rid, 0)

    calls = max_calls = 0
    assert (
        sender._build_kv_write_meta(task, _req(9010, "gen", np.array([-1, -1]))).src_ptrs.size == 0
    )
    assert calls == 1
    vt = _host_mla_table(num_layers=2, split_host_layers=(1,), num_slots=4, host_num_slots=8)
    registrar.register("gen_vram", 0, _mla_rank("gen_vram", vt))
    with pytest.raises(ValueError, match="outside registered pool bounds"):
        sender._build_kv_write_meta(task, _req(903, "gen_vram", np.array([1, 5])))
    registrar.register(
        "gen_res", 0, _mla_rank("gen_res", _host_mla_table(num_layers=2, num_slots=8))
    )
    calls = 0

    class _NoMax(np.ndarray):
        def max(self, *a, **k):
            nonlocal max_calls
            max_calls += 1
            return super().max(*a, **k)

    real_asarray = transfer_mod.np.asarray
    monkeypatch.setattr(
        transfer_mod.np,
        "asarray",
        lambda a, *args, **kwargs: (
            real_asarray(a, *args, **kwargs).view(_NoMax)
            if isinstance(a, _NoMax)
            else real_asarray(a, *args, **kwargs)
        ),
    )
    src_nm = np.array([0, 2], dtype=np.int64).view(_NoMax)
    dst_nm = np.array([1, 3], dtype=np.int64).view(_NoMax)
    task_res = transfer_mod.KVSendTask(
        Chunk([src_nm], [CacheKind.PAGED], TokenRange(0, 64), True),
        DisaggregatedParams(disagg_request_id=904),
        slice_id=0,
        prompt_len=64,
    )
    # Control: host-pool split executes both .max() reductions once on the cached projection.
    assert sender._build_kv_write_meta(task_res, _req(9040, "gen", dst_nm)).src_ptrs.size > 0
    assert calls == 1 and max_calls == 2
    # Resident-only VRAM handoff stays uncached and skips both .max() reductions.
    calls = max_calls = 0
    assert sender._build_kv_write_meta(task_res, _req(904, "gen_res", dst_nm)).src_ptrs.size > 0
    assert calls == 2 and max_calls == 0


def _unowned_direct_sender(meta, *, timeout_s: float = 0.001, need_aux: bool = False):
    s = object.__new__(transfer_mod.Sender)
    s._enforce_physical_ownership = s._context_first_ownership = s._shutdown_requested = False
    s._agent_failed = False
    s._device_id = s._instance_rank = s._agent_generation = 0
    s._fabric, s._recover_agent, s._retirement_timeout_s = None, Mock(), timeout_s
    s._agent = Mock(check_remote_descs=Mock(return_value=True), bounce_enabled=False)
    s._loaded_remote_agents_lock, s._admission_lock = threading.Lock(), threading.Lock()
    s._loaded_remote_agents, s._remote_agent_descriptors = {meta.peer_name}, {meta.peer_name: b"p"}
    s._deferred_remote_agents, s._peer_transfer_counts = {}, {}
    s._agent_operation_gate, s._unreleased_statuses = transfer_mod._AgentOperationGate(), []
    s._sessions_lock, s.setup_session, s.clear_session = threading.Lock(), Mock(), Mock()
    s._get_req_info = Mock(return_value={})
    params = DisaggregatedParams(disagg_request_id=meta.unique_rid)
    sess = transfer_mod.TxSession(meta.unique_rid, params, s, prompt_embeds_digest=None)
    sess._need_aux = need_aux
    sess.kv_tasks.append(meta.task)
    s._sessions = {meta.unique_rid: sess}
    return s, sess


@pytest.mark.cpu_only
def test_direct_recovery_bounce_gen_skips_fabric_before_first_post_timeout(monkeypatch):
    vram_table = build_page_table_from_manager(_manager(False))
    _, meta = _sender_and_meta(vram_table, vram_table)
    meta.requires_destination_drain, meta.kv_result_report_token = True, b"tok-fabric-skip"
    meta.peer_endpoint, fabric_job = "tcp://gen:9000", object()
    sender, _ = _unowned_direct_sender(meta)
    sender._fabric = Mock(prepare=Mock(return_value=fabric_job))
    assert isinstance(sender._build_kv_request(meta, owned=False), transfer_mod.TransferRequest)
    sender._fabric.prepare.assert_not_called()
    meta.requires_destination_drain = False
    assert sender._build_kv_request(meta, owned=False) is fabric_job
    meta.requires_destination_drain, sender._recover_agent = True, None
    assert sender._build_kv_request(meta, owned=False) is fabric_job
    assert sender._fabric.prepare.call_count == 2
    sender._fabric.prepare.reset_mock()
    sender._recover_agent, dealer = Mock(), Mock()
    sender._get_result_dealer = Mock(return_value=dealer)
    ticks = iter([0.0, 0.0, 0.002])
    monkeypatch.setattr(transfer_mod.time, "monotonic", lambda: next(ticks, 0.002))
    sender._deliver_kv_to_agent(meta)
    sender._fabric.prepare.assert_not_called()
    assert sender._agent.submit_transfer_requests.call_count == 0
    msg = dealer.send.call_args.args[0]
    not_sub = transfer_mod._AGENT_RESULT_CODE[transfer_mod.AgentResult.NOT_SUBMITTED]
    assert transfer_mod._KV_RESULT_FRAME.unpack(msg[1])[4] == not_sub
    assert msg[2] == b"tok-fabric-skip"


@pytest.mark.cpu_only
def test_rejection_and_failed_quiesced_retry_once_via_try_send_and_settle_gen(monkeypatch):
    import queue as queue_mod

    def _flaky(err="drop", retry=None):
        ts = retry if retry is not None else Mock(return_value=True)
        return SimpleNamespace(send=Mock(side_effect=ConnectionError(err)), try_send=ts)

    vram_table = build_page_table_from_manager(_manager(False))
    _, meta = _sender_and_meta(vram_table, vram_table)
    meta.requires_destination_drain, meta.kv_result_report_token = True, b"tok-retry-kv"
    meta.peer_endpoint = "tcp://gen:9001"
    sender, _ = _unowned_direct_sender(meta, need_aux=True)

    # 1) Direct KV no-submission (2ms admission delay, 1ms budget, 1 failed KV send) settles GEN.
    delivered, endpoints, mt = [], [], transfer_mod.MessageType

    def _kv_drop(msg):
        if msg[0] == mt.KV_AGENT_RESULT:
            raise ConnectionError("drop")
        delivered.append(msg)

    ts = Mock(side_effect=lambda m: (delivered.append(m), True)[1])
    dealer = SimpleNamespace(send=_kv_drop, try_send=ts)
    sender._get_result_dealer = Mock(side_effect=lambda ep: (endpoints.append(ep), dealer)[1])
    ticks = iter([0.0, 0.0, 0.002])
    monkeypatch.setattr(transfer_mod.time, "monotonic", lambda: next(ticks, 0.002))
    sender._deliver_kv_to_agent(meta)
    assert [m[0] for m in delivered] == [mt.AUX_AGENT_RESULT, mt.KV_AGENT_RESULT]
    assert endpoints == ["tcp://gen:9001"] * 3 and delivered[1][2] == b"tok-retry-kv"

    rx_host = object.__new__(transfer_mod.Receiver)
    rx_host._enforce_physical_ownership, rx_host._agent = False, Mock(bounce_enabled=True)
    rx_host._sessions_lock, rx_host._sessions = threading.Lock(), {}
    rx_host.setup_session = rx_host.dispatch_task = rx_host.clear_session = Mock()
    rx_host.send_cancel_to_senders = Mock(return_value=set())
    rx_host._registrar = Mock(self_rank_info=SimpleNamespace(instance_name="gen", instance_rank=0))
    gf = transfer_mod.DisaggScheduleStyle.GENERATION_FIRST
    rx_p = DisaggregatedParams(disagg_request_id=meta.unique_rid, schedule_style=gf)
    rx = transfer_mod.RxSession(meta.unique_rid, rx_p, rx_host, prompt_embeds_digest=None)
    rx.receive(Chunk([np.array([0], dtype=np.int64)], [CacheKind.PAGED], TokenRange(0, 16), True))
    rx._kv_tasks[0]._kv_result_report_tokens = {0: b"tok-retry-kv"}
    rx._kv_tasks[0].expected_transfers, rx._aux_expected_writers = 1, 1
    rx._uses_legacy_bounce, rx_host._get_session = True, lambda _: rx
    transfer_mod.Receiver._process_aux_agent_result(rx_host, b"", delivered[0])
    transfer_mod.Receiver._process_kv_agent_result(rx_host, b"", delivered[1])
    assert rx.close() is True
    for retry_fn in (Mock(return_value=False), Mock(side_effect=OSError("still down"))):
        sender._get_result_dealer = Mock(return_value=_flaky("fail", retry_fn))
        with pytest.raises((ConnectionError, OSError)):
            sender._send_kv_no_submission(meta)

    # 2) Queued refusal tuple & direct AUX rejection retry once on same endpoint; AUX precedes KV.
    q_dealer = _flaky()
    sender._get_or_connect_thread_dealer = Mock(return_value=q_dealer)
    sender._pending_settlements, sender._thread_local = [{}], threading.local()
    sender._send_task_queues = [queue_mod.Queue()]
    refusal_msg = sender._no_submission_msg(meta.unique_rid, 0, b"tok-queued")
    for item in (("tcp://gen:9002", refusal_msg), None):
        sender._send_task_queues[0].put(item)
    monkeypatch.setattr(transfer_mod.torch.cuda, "set_device", Mock())
    monkeypatch.setattr(transfer_mod.cudart, "cudaSetDevice", Mock(return_value=0))
    monkeypatch.setattr(transfer_mod, "CUASSERT", Mock())
    sender._process_task_queue(0)
    q_dealer.try_send.assert_called_once_with(refusal_msg)

    aux_p = DisaggregatedParams(disagg_request_id=meta.unique_rid)
    aux_task = transfer_mod.AuxSendTask(aux_p, slot=0)
    sess_aux = transfer_mod.TxSession(meta.unique_rid, aux_p, sender, prompt_embeds_digest=None)
    sess_aux.aux_task, sender._sessions = aux_task, {meta.unique_rid: sess_aux}
    a1, aux_dealer = np.array([16], dtype=np.int64), _flaky()
    aux_meta = transfer_mod.WriteMeta(
        aux_task, 1, "gen0", 0, "tcp://gen:9003", meta.unique_rid, a1, a1, a1
    )
    aux_meta.meta_type, aux_meta.kv_result_report_token = transfer_mod.WriteMetaType.AUX, b"tok-aux"
    sender._get_result_dealer = Mock(return_value=aux_dealer)
    sender._submit_transfer = Mock(side_effect=transfer_mod._TransferNotSubmittedError("refused"))
    settled_ranks: list[int] = []
    sender._settle_peer_after_aux = lambda _s, r: settled_ranks.append(r)
    sender._deliver_aux_to_agent(aux_meta)
    assert aux_dealer.try_send.call_args.args[0][4] == b"tok-aux" and settled_ranks == [0]

    # 3) Certified suffix FAILED_QUIESCED retries once & settles writer; lost SUCCESS never retries.
    _, meta_p = _sender_and_meta(vram_table, build_page_table_from_manager(_manager(True)))
    meta_p.requires_destination_drain, meta_p.kv_result_report_token = True, b"tok-suffix"
    meta_p.peer_endpoint = "tcp://gen:9004"
    sender_p, sess_p = _unowned_direct_sender(meta_p)
    sender_p._recover_agent, sender_p._num_threads = None, 1
    sender_p._send_task_queues = [queue_mod.Queue()]
    req_info = transfer_mod.RecvReqInfo(meta_p.unique_rid, "gen", 0, [], meta_p.unique_rid, 0)
    req_info.wants_no_submission_result, req_info.kv_result_report_token = True, b"tok-suffix"
    sender_p._get_req_info = Mock(return_value={0: req_info})
    sender_p._get_result_receiver_endpoint = Mock(return_value="tcp://gen:9004")
    ok_st = Mock(
        wait=Mock(return_value=True), wait_for_bounce_scatter_drain=Mock(return_value=True)
    )
    sub_err = Mock(side_effect=[ok_st, TransferRequestCreationError("createXferReq")])
    sender_p._agent = Mock(submit_transfer_requests=sub_err, bounce_enabled=True)
    sender_p._agent.check_remote_descs = Mock(return_value=True)
    fq_dealer = _flaky()
    sender_p._get_result_dealer = Mock(return_value=fq_dealer)
    sender_p._deliver_kv_to_agent(meta_p)
    retried = fq_dealer.try_send.call_args.args[0]
    fq_code = transfer_mod._AGENT_RESULT_CODE[transfer_mod.AgentResult.FAILED_QUIESCED]
    assert transfer_mod._KV_RESULT_FRAME.unpack(retried[1])[4:] == (fq_code, 0)
    assert retried[2] == b"tok-suffix" and sess_p._kv_settled_peer_ranks == {0}
    assert sess_p.close() is True and sender_p._send_task_queues[0].empty()

    succ_dealer = _flaky("lost")
    sender_p._get_result_dealer = Mock(return_value=succ_dealer)
    _, meta_s = _sender_and_meta(vram_table, vram_table)
    meta_s.requires_destination_drain, meta_s.peer_endpoint = True, "tcp://gen:9005"
    sess_s = transfer_mod.TxSession(meta_s.unique_rid, aux_p, sender_p, prompt_embeds_digest=None)
    sess_s.kv_tasks.append(meta_s.task)
    sender_p._sessions[meta_s.unique_rid] = sess_s
    sender_p._agent.submit_transfer_requests = Mock(return_value=ok_st)
    with pytest.raises(ConnectionError, match="lost"):
        sender_p._deliver_kv_to_agent(meta_s)
    succ_dealer.try_send.assert_not_called()


@pytest.mark.cpu_only
def test_sibling_fence_preserves_released_disconnect_hold_and_late_probe_recovery(monkeypatch):
    now, repl_agents = [0.0], []
    monkeypatch.setattr(transfer_mod, "time", SimpleNamespace(monotonic=lambda: now[0]))

    def _mk(n: str) -> Mock:
        a = Mock(name=n)
        a.check_remote_descs.return_value, a.get_local_agent_desc.return_value = True, b"r"
        return a

    def _task():
        return SimpleNamespace(lock=threading.Lock(), _native_inflight=0, _unique_rid=1)

    def _disc():
        st = Mock(in_progress=False, release=Mock(return_value=True), wait=Mock(return_value=False))
        st.last_status_str.return_value = "NIXL_ERR_REMOTE_DISCONNECT"
        return st

    old_agent, worker = _mk("ctx0"), object.__new__(transfer_mod.TransferWorker)
    worker._agent, worker._registered_mem, worker._kv_dram_registered_mem = old_agent, [], []
    worker._rank_info = SimpleNamespace(transfer_engine_info=b"old")
    rx_stub = SimpleNamespace(_sessions_lock=threading.Lock(), _agent=old_agent, shutdown=Mock())
    rx_stub._sessions, rx_stub._sender_ep_instance_map, rx_stub._sender_ep_layouts = {}, {}, {}
    worker._receiver = rx_stub
    worker._new_agent = lambda: (repl_agents.append(_mk(f"r{len(repl_agents)}")) or repl_agents[-1])
    gate, lock_obs, raw_lock = transfer_mod._AgentOperationGate(), [], threading.Lock()

    class _ObsLock:
        def __enter__(self):
            raw_lock.acquire()
            lock_obs.append((gate._metadata_active, gate._active_transfers))

        def __exit__(self, *a):
            raw_lock.release()

    req = SimpleNamespace(op=transfer_mod.TransferOp.WRITE, remote_name="decode11", dst_descs=b"d")
    stub = SimpleNamespace(unique_rid=1, peer_name="decode11", task=_task())
    sender, _ = _unowned_direct_sender(stub, timeout_s=10.0)
    sender._agent, sender._agent_operation_gate = old_agent, gate
    sender._loaded_remote_agents_lock = _ObsLock()
    sender._loaded_remote_agents = {"decode11", "other0"}
    sender._remote_agent_descriptors = {"decode11": b"peer", "other0": b"other"}
    sender._peer_instance_names = {"decode11": "decode", "other0": "other"}
    sender._recover_agent = Mock(side_effect=worker._recover_transfer_agent)
    sender._recovery_fatal_callback, worker._sender = Mock(), sender
    old_agent.submit_transfer_requests.return_value = _disc()
    disc_res = (False, "NIXL_ERR_REMOTE_DISCONNECT")
    assert sender._submit_direct_transfer(_task(), 0, (req,), None, 0) == disc_res
    assert lock_obs and all((not m and t == 1) for m, t in lock_obs)
    lock_obs.clear()
    # 11s repeat probe overruns deadline at t=12 while sibling fences & recovers concurrently.
    now[0], rec_started, rec_done, rec_thread = 1.0, threading.Event(), threading.Event(), []

    def _overdue_submit(_member):
        now[0] += 11.0
        sender._agent_failed = True
        th = threading.Thread(
            target=lambda: (rec_started.set(), worker._recover_transfer_agent(0), rec_done.set())
        )
        rec_thread.append(th)
        th.start()
        assert rec_started.wait(5.0)
        return _disc()

    old_agent.submit_transfer_requests.side_effect = _overdue_submit
    assert sender._submit_direct_transfer(_task(), 0, (req,), None, 0) == disc_res
    rec_thread[0].join(timeout=5.0)
    assert rec_done.is_set() and sender._agent_generation == 1 and (True, 0) in lock_obs
    assert {c.args[0] for c in repl_agents[0].load_remote_agent.call_args_list} == {"other0"}
    assert sender._instance_probe_hold_until["decode"] == pytest.approx(111.0)
    for blocked_t in (12.0, 110.9):
        now[0] = blocked_t
        with pytest.raises(transfer_mod._TransferNotSubmittedError):
            sender._submit_direct_transfer(_task(), 0, (req,), None, 1)
    # Late successful probe under sibling fence clears disconnect failures & hold before rebuild.
    now[0] = 111.0
    ok = Mock(in_progress=False, release=Mock(return_value=True), wait=Mock(return_value=True))
    repl_agents[0].submit_transfer_requests.side_effect = lambda _m: (
        setattr(sender, "_agent_failed", True) or ok
    )
    assert sender._submit_direct_transfer(_task(), 0, (req,), None, 1) == (True, None)
    assert sender._agent_generation == 2
    assert "decode11" in {c.args[0] for c in repl_agents[1].load_remote_agent.call_args_list}
    assert not sender._peer_disconnect_failures and not sender._instance_probe_hold_until
    # Replacement-descriptor guard, shutdown guard, and prepare_shutdown writer->descriptor order.
    sender._deferred_remote_agents["decode11"] = (b"replacement", 0.0)
    with sender._loaded_remote_agents_lock:
        sender._handle_peer_disconnect_locked("decode11", 2, wait_s=5.0)
    assert sender._deferred_remote_agents["decode11"] == (b"replacement", 0.0)
    sender._deferred_remote_agents.clear()
    lock_obs.clear()
    unrel = (Mock(release=Mock(return_value=True)), _task(), threading.Event())
    sender._unreleased_statuses, sender.shutdown = [unrel], Mock()
    worker.request_shutdown = lambda: setattr(sender, "_shutdown_requested", True)
    worker.prepare_shutdown()
    assert (True, 0) in lock_obs
    with sender._loaded_remote_agents_lock:
        sender._handle_peer_disconnect_locked("decode11", 2, wait_s=5.0)
    assert "decode11" not in sender._deferred_remote_agents

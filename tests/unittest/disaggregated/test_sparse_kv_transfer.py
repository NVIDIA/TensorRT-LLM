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
from tensorrt_llm._torch.disaggregation.base.agent import MemoryType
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


@pytest.mark.parametrize("first_completes", [False, True])
def test_grouped_submission_submits_all_members_before_waiting(first_completes: bool) -> None:
    sender, meta = _sender_and_meta(
        build_page_table_from_manager(_manager(False)),
        build_page_table_from_manager(_manager(True)),
    )
    sender._enforce_physical_ownership = False
    events: list[str] = []

    def make_status(label: str, ok: bool) -> Mock:
        def _wait() -> bool:
            events.append(f"wait:{label}")
            return ok

        status = Mock(wait=Mock(side_effect=_wait))
        status.last_status_str.return_value = "ERROR"
        return status

    first = make_status("vram", first_completes)
    second = make_status("dram", True)

    def submit(request):
        idx = sender._agent.submit_transfer_requests.call_count
        events.append(f"submit:{idx}")
        if idx == 1:
            return first
        # Member 0 must not have been waited on yet so VRAM->VRAM and VRAM->DRAM overlap.
        first.wait.assert_not_called()
        if first_completes:
            raise RuntimeError("second submission failed")
        return second

    sender._agent = Mock(submit_transfer_requests=Mock(side_effect=submit), bounce_enabled=False)
    request = sender._make_agent_request(meta, 3)
    if first_completes:
        assert sender._submit_transfer(meta.task, 0, request) == (
            False,
            "second submission failed",
        )
        # Member 0 was already submitted, so it must still be waited on before returning.
        first.wait.assert_called_once()
        assert events == ["submit:1", "submit:2", "wait:vram"]
    else:
        assert sender._submit_transfer(meta.task, 0, request) == (False, "ERROR")
        assert sender._agent.submit_transfer_requests.call_count == 2
        first.wait.assert_called_once()
        second.wait.assert_called_once()
        assert events == ["submit:1", "submit:2", "wait:vram", "wait:dram"]


def test_bounce_grouped_submission_overlaps_and_retains_all_undrained_statuses() -> None:
    sender, meta = _sender_and_meta(
        build_page_table_from_manager(_manager(False)),
        build_page_table_from_manager(_manager(True)),
    )
    sender._enforce_physical_ownership = False
    events: list[str] = []

    def make_bounce_status(label: str, ok: bool, drained: bool) -> Mock:
        def _wait() -> bool:
            events.append(f"wait:{label}")
            return ok

        status = Mock(
            wait=Mock(side_effect=_wait),
            wait_for_bounce_scatter_drain=Mock(return_value=drained),
        )
        status.last_status_str.return_value = f"bounce-err-{label}"
        return status

    vram_status = make_bounce_status("vram", ok=True, drained=True)
    dram_status = make_bounce_status("dram", ok=False, drained=False)

    def submit(request):
        idx = sender._agent.submit_transfer_requests.call_count
        events.append(f"submit:{idx}")
        if idx == 1:
            return vram_status
        vram_status.wait.assert_not_called()
        return dram_status

    sender._agent = Mock(submit_transfer_requests=Mock(side_effect=submit), bounce_enabled=True)
    sender._agent.check_remote_descs.return_value = True
    request = sender._make_agent_request(meta, 3)

    with pytest.raises(transfer_mod._DestinationDrainUnproven, match="bounce-err-dram") as exc_info:
        sender._submit_transfer(meta.task, 0, request)
    assert exc_info.value.status is dram_status
    assert events == ["submit:1", "submit:2", "wait:vram", "wait:dram"]
    assert meta.task._native_inflight == 0

    # When both members fail and remain undrained, _BounceDrainGroupStatus aggregates both.
    events.clear()
    vram_undrained = make_bounce_status("vram", ok=False, drained=False)
    dram_undrained = make_bounce_status("dram", ok=False, drained=False)

    def submit_both_fail(request):
        idx = sender._agent.submit_transfer_requests.call_count
        events.append(f"submit:{idx}")
        if idx == 1:
            return vram_undrained
        vram_undrained.wait.assert_not_called()
        return dram_undrained

    sender._agent = Mock(
        submit_transfer_requests=Mock(side_effect=submit_both_fail), bounce_enabled=True
    )
    sender._agent.check_remote_descs.return_value = True
    with pytest.raises(
        transfer_mod._DestinationDrainUnproven, match="bounce-err-vram"
    ) as exc_info2:
        sender._submit_transfer(meta.task, 0, request)
    assert isinstance(exc_info2.value.status, transfer_mod._BounceDrainGroupStatus)
    assert events == ["submit:1", "submit:2", "wait:vram", "wait:dram"]
    assert meta.task._native_inflight == 0

    # Still undrained until both members report drained.
    vram_undrained.wait_for_bounce_scatter_drain.reset_mock()
    dram_undrained.wait_for_bounce_scatter_drain.reset_mock()
    vram_undrained.wait_for_bounce_scatter_drain.return_value = True
    dram_undrained.wait_for_bounce_scatter_drain.return_value = False
    assert exc_info2.value.status.wait_for_bounce_scatter_drain(0) is False
    vram_undrained.wait_for_bounce_scatter_drain.assert_called_once_with(0)
    dram_undrained.wait_for_bounce_scatter_drain.assert_called_once_with(0)

    vram_undrained.wait_for_bounce_scatter_drain.reset_mock()
    dram_undrained.wait_for_bounce_scatter_drain.reset_mock()
    vram_undrained.wait_for_bounce_scatter_drain.return_value = True
    dram_undrained.wait_for_bounce_scatter_drain.return_value = True
    assert exc_info2.value.status.wait_for_bounce_scatter_drain(0) is True
    vram_undrained.wait_for_bounce_scatter_drain.assert_called_once_with(0)
    dram_undrained.wait_for_bounce_scatter_drain.assert_called_once_with(0)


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
        _peer_disconnect_failures={"gen0": 2},
        _unreleased_statuses=[],
        _shutdown_requested=False,
    )
    ok_status = Mock(
        in_progress=False,
        wait=Mock(return_value=True),
        release=Mock(return_value=True),
    )
    backend_err = Mock(
        in_progress=False,
        wait=Mock(return_value=False),
        release=Mock(return_value=True),
        last_status_str=Mock(return_value="NIXL_ERR_BACKEND"),
    )
    sender._agent.check_remote_descs.return_value = True
    events: list[str] = []

    def submit(request):
        idx = sender._agent.submit_transfer_requests.call_count
        events.append(f"submit:{idx}")
        if idx == 1:
            return ok_status
        ok_status.wait.assert_not_called()
        return backend_err

    sender._agent.submit_transfer_requests.side_effect = submit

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
    task = transfer_mod.SendTaskBase(DisaggregatedParams(disagg_request_id=701))
    assert sender._submit_transfer(task, 0, group, agent_generation=0) == (
        False,
        "NIXL_ERR_BACKEND",
    )
    assert events == ["submit:1", "submit:2"]
    ok_status.wait.assert_called_once()
    backend_err.wait.assert_called_once()
    # Member 0 (VRAM->VRAM) succeeded, but member 1 (VRAM->DRAM) failed with a retired
    # non-disconnect error: gen0's disconnect failure backoff count must not be cleared.
    assert sender._peer_disconnect_failures == {"gen0": 2}


def test_non_recovery_member1_runtime_error_sends_failed_and_finishes_kv_write() -> None:
    sender, meta = _sender_and_meta(
        build_page_table_from_manager(_manager(False)),
        build_page_table_from_manager(_manager(True)),
    )
    sender._enforce_physical_ownership = False
    sender._context_first_ownership = False
    sender._recover_agent = None
    sender._sessions_lock = threading.Lock()
    sender._device_id = 3
    sender._instance_rank = 0
    sender._pending_settlements = [{}]

    task = meta.task
    assert isinstance(task, transfer_mod.KVSendTask)
    session = object.__new__(transfer_mod.TxSession)
    session._base_args = SimpleNamespace(params=DisaggregatedParams(disagg_request_id=401))
    session.request_id = 401
    session._sender = sender
    session.kv_tasks = [task]
    session.aux_task = None
    session.lock = threading.Lock()
    session._closed = False
    session._routed_cancelled = False
    session._terminal_status = None
    session._exception = None
    session._has_last_slice = True
    session._need_aux = False
    session._enforce_physical_ownership = False
    session._retirement = None
    session._logical_outcomes = transfer_mod._LogicalOutcomes(None)
    session._kv_writing_peer_ranks = set()
    session._kv_settled_peer_ranks = set()
    session._aux_held_peer_ranks = set()
    session._direct_aux_started_peer_ranks = set()
    session._reported_aux_peer_ranks = set()
    session.receiver_ready = True
    sender._peer_requests_lock = threading.Lock()
    sender._peer_requests = {}
    sender._sessions = {401: session}

    first = Mock(wait=Mock(return_value=True))
    sender._agent = Mock(bounce_enabled=False)
    sender._agent.check_remote_descs.return_value = True
    sender._agent.submit_transfer_requests.side_effect = [
        first,
        RuntimeError("member 1 DRAM submit failed"),
    ]
    dealer = Mock()
    sender._get_result_dealer = Mock(return_value=dealer)

    sender._deliver_kv_to_agent(meta)

    assert task.status == transfer_mod.TaskStatus.ERROR
    assert task._native_inflight == 0
    assert session._kv_writing_peer_ranks == set()
    dealer.send.assert_called_once()
    sent_msg = dealer.send.call_args.args[0]
    assert sent_msg[0] == transfer_mod.MessageType.KV_AGENT_RESULT
    _, _, _, _, result_code, transfer_size = transfer_mod._KV_RESULT_FRAME.unpack(sent_msg[1])
    assert transfer_mod._AGENT_RESULT_BY_CODE[result_code] == transfer_mod.AgentResult.FAILED
    assert transfer_size == 0

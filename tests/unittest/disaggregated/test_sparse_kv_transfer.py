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
from unittest.mock import Mock

import numpy as np
import pytest
from test_common.interface_checks import mock_target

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
    KVCachePageTable,
    MapperKind,
    PhysicalPool,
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
        get_disagg_ignored_roles=mock_target(
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:KVCacheManagerV2."
            "get_disagg_ignored_roles",
            bound=True,
        )(lambda: frozenset()),
        impl=impl,
        pp_layers=[0, 1],
        num_kv_heads_per_layer=[1, 1],
        mixed_precision_high_layers={},
        get_disagg_role_mapper_kinds=mock_target(
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:KVCacheManagerV2."
            "get_disagg_role_mapper_kinds",
            bound=True,
        )(lambda: {Role.ALL: MapperKind.REPLICATED}),
        get_disagg_role_layouts=mock_target(
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:KVCacheManagerV2."
            "get_disagg_role_layouts",
            bound=True,
        )(lambda: {}),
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


@mock_target("tensorrt_llm._torch.disaggregation.native.transfer:KVRecvTask")
class _UnownedRecvTask(transfer_mod.KVRecvTask):
    def __init__(
        self,
        unique_rid: int | None,
        chunk: Chunk,
        slice_id: int,
        params: DisaggregatedParams,
        aux_slot: int | None,
        expected_write_bytes: int | None = None,
    ):
        super().__init__(unique_rid, chunk, slice_id, params, aux_slot, expected_write_bytes)
        self._enforce_physical_ownership = False
        self._perf_timer = None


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
    req_info = transfer_mod.RecvReqInfo(1, "gen", 0, [np.array([0])], 401)
    task = _UnownedRecvTask(
        unique_rid=401,
        chunk=Chunk(
            req_info.block_ids_per_layer_groups,
            [group.kind for group in dst.page_table.layer_groups],
            TokenRange(0, dst.page_table.tokens_per_block),
            True,
        ),
        slice_id=0,
        params=DisaggregatedParams(ctx_dp_rank=0, ctx_request_id=req_info.sender_req_id),
        aux_slot=None,
    )

    receiver.dispatch_task(task)
    assert task.expected_transfers == 1
    receiver._request_sender_data.assert_called_once()
    endpoint, payload, token = receiver._request_sender_data.call_args.args
    assert endpoint == src.sender_endpoints[0]
    assert token == task._kv_result_report_tokens[0]
    sent = transfer_mod.RecvReqInfo.from_bytes(payload)
    assert sent.sender_req_id == req_info.sender_req_id
    assert sent.unique_rid == task._unique_rid
    assert sent.slice_id == task.slice_id
    assert sent.instance_name == dst.instance_name
    assert sent.instance_rank == dst.instance_rank
    np.testing.assert_array_equal(
        sent.block_ids_per_layer_groups, req_info.block_ids_per_layer_groups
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
def test_legacy_grouped_submission_waits_before_submitting_next(first_completes: bool) -> None:
    sender, meta = _sender_and_meta(
        build_page_table_from_manager(_manager(False)),
        build_page_table_from_manager(_manager(True)),
    )
    sender._enforce_physical_ownership = False
    first = Mock(wait=Mock(return_value=first_completes))
    first.last_status_str.return_value = "ERROR"

    def submit(request):
        if sender._agent.submit_transfer_requests.call_count == 1:
            return first
        first.wait.assert_called_once()
        raise RuntimeError("second submission failed")

    sender._agent = Mock(submit_transfer_requests=Mock(side_effect=submit))
    request = sender._make_agent_request(meta, 3)
    if first_completes:
        with pytest.raises(RuntimeError, match="second submission failed"):
            sender._submit_transfer(meta.task, 0, request)
    else:
        assert sender._submit_transfer(meta.task, 0, request) == (False, "ERROR")
        assert sender._agent.submit_transfer_requests.call_count == 1

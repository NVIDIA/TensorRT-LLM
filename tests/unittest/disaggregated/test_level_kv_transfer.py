# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The low-precision GPU level (gpu.lo) in the KV transfer of disaggregated serving, on plain data.

The messages, the pairing level by level, the comparison at first contact, the level list and the start-up
refusals, without a GPU or a manager.
"""

import base64
from types import SimpleNamespace
from unittest.mock import MagicMock

import msgpack
import numpy as np
import pytest

from tensorrt_llm._torch.disaggregation.base import CacheKind, TokenRange
from tensorrt_llm._torch.disaggregation.native.extent import Chunk
from tensorrt_llm._torch.disaggregation.native.mixers.attention.spec import AttentionInfo
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
from tensorrt_llm._torch.disaggregation.native.transfer import RecvReqInfo, Sender
from tensorrt_llm._torch.disaggregation.resource import levels as lv
from tensorrt_llm._torch.disaggregation.resource.page import PhysicalPool
from tensorrt_llm._torch.disaggregation.transceiver import (
    KvCacheTransceiverV2,
    _chunk_bytes_by_kind,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm.disaggregated_params import (
    KV_LEVEL_LIST_MAGIC,
    DisaggregatedParams,
    DisaggScheduleStyle,
)
from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig

pytestmark = pytest.mark.cpu_only

T = 32  # tokens per block
LO_PAGE = 967_296  # one page of a block in gpu.lo (bytes)


def _pools(base=0x7000_0000, page=LO_PAGE, low_format="fp8rope", slots=64):
    return [
        lv.LowPool(0, PhysicalPool(base_address=base, slot_bytes=page, num_slots=slots), low_format)
    ]


def _rank_info(low_pools=None, tp_size=1) -> RankInfo:
    return RankInfo(
        instance_name="ctx",
        instance_rank=0,
        tp_size=tp_size,
        tp_rank=0,
        pp_size=1,
        pp_rank=0,
        layer_num_per_pp=[2],
        sender_endpoints=["tcp://127.0.0.1:1"],
        self_endpoint="tcp://127.0.0.1:2",
        transfer_engine_info=b"agent",
        attention=AttentionInfo(1, T, 576, 1, False, True),
        low_pools=low_pools,
    )


def _tables(tables):
    return None if tables is None else [np.asarray(tables, dtype=np.int64)]


def _recv(block_ids, low_block_ids=None) -> RecvReqInfo:
    return RecvReqInfo(
        sender_req_id=11,
        instance_name="gen",
        instance_rank=0,
        block_ids_per_layer_groups=_tables(block_ids),
        unique_rid=12,
        low_block_ids_per_layer_groups=_tables(low_block_ids),
    )


def _chunk(block_ids, low_block_ids=None) -> Chunk:
    return Chunk(
        block_ids_per_layer_groups=_tables(block_ids),
        kind_per_layer_group=[CacheKind.PAGED],
        token_range=TokenRange(start=0, end=len(block_ids) * T),
        is_last=True,
        low_block_ids_per_layer_groups=_tables(low_block_ids),
    )


def _fragments(src: Chunk, dst: RecvReqInfo, here=None, there=None):
    sender = SimpleNamespace(
        _registrar=SimpleNamespace(
            self_rank_info=SimpleNamespace(low_pools=here),
            self_extractor=SimpleNamespace(page_table=SimpleNamespace(tokens_per_block=T)),
        )
    )
    task = SimpleNamespace(_chunk=src, _unique_rid=12)
    return Sender._low_level_fragments(sender, task, dst, SimpleNamespace(low_pools=there))


def test_without_levels_the_messages_carry_mains_keys():
    packed = msgpack.unpackb(_rank_info().to_bytes(), strict_map_key=False)
    # The fields of main's RankInfo at the base commit, in its order; fields present only when used are absent.
    assert list(packed) == [
        "instance_name", "instance_rank", "tp_size", "tp_rank", "pp_size", "pp_rank", "layer_num_per_pp",
        "sender_endpoints", "self_endpoint", "transfer_engine_info", "dp_size", "dp_rank", "cp_size", "cp_rank",
        "device_id", "attention", "aux_meta", "page_table", "bounded_replay_on_generation", "protocol_version",
        "num_draft_layers",
    ]  # fmt: skip
    assert packed["protocol_version"] == _rank_info().protocol_version
    assert RankInfo.from_bytes(_rank_info().to_bytes()).low_pools is None
    request = _recv([3, -1, 5])
    assert list(msgpack.unpackb(request.to_bytes(), raw=False)) == [
        "sender_req_id", "instance_name", "instance_rank", "block_ids_per_layer_groups", "unique_rid",
        "dst_start_token", "aux_slot", "slice_id", "context_first",
    ]  # fmt: skip
    assert RecvReqInfo.from_bytes(request.to_bytes()).low_block_ids_per_layer_groups is None
    assert _fragments(_chunk([4, 2, 9]), request) == []
    # Main's count of a chunk's bytes is main's function, with main's two arguments.
    layer_group = SimpleNamespace(kind=CacheKind.PAGED, pool_views=[])
    page_table = SimpleNamespace(layer_groups=[layer_group])
    assert _chunk_bytes_by_kind(page_table, _chunk([4, 2, 9])) == (0, 0)
    assert lv.describe_low_pools(object()) is None  # not a KVCacheManagerV2: nothing of it is read


def test_the_gpu_lo_pools_and_tables_go_on_the_wire():
    info = _rank_info(_pools())
    packed = msgpack.unpackb(info.to_bytes(), strict_map_key=False)
    assert list(packed)[-1] == "low_pools" and packed["low_pools"][0]["format"] == "fp8rope"
    assert RankInfo.from_bytes(info.to_bytes()).low_pools == _pools()
    back = RecvReqInfo.from_bytes(_recv([3, -1, -1, 5], [-1, 8, 6, -1]).to_bytes())
    assert back.low_block_ids_per_layer_groups[0].tolist() == [-1, 8, 6, -1]
    assert back.block_ids_per_layer_groups[0].tolist() == [3, -1, -1, 5]


def test_each_level_is_paired_with_the_same_level_of_the_peer():
    here, there = _pools(), _pools(base=0x9000_0000)
    # Blocks 0, 1 and 7, 8, 9 in level 0, blocks 2 to 6 in gpu.lo on the context server; the generation
    # server has blocks 0 and 1 already (-1 in both of its tables).
    src = _chunk([4, 2, -1, -1, -1, -1, -1, 9, 0, 7], [-1, -1, 30, 31, 32, 33, 34, -1, -1, -1])
    dst = _recv([-1, -1, -1, -1, -1, -1, -1, 12, 3, 8], [-1, -1, 5, 4, 3, 2, 1, -1, -1, -1])
    # Level 0 is paired by main's rule on main's tables, where the gpu.lo blocks are holes.
    hi = src.block_ids_per_layer_groups[0], dst.block_ids_per_layer_groups[0]
    assert Sender._paired_ordinals(*hi).tolist() == [7, 8, 9]
    ((src_ptrs, dst_ptrs, page_bytes, memory_types),) = _fragments(src, dst, here, there)
    assert page_bytes == LO_PAGE and memory_types == ("VRAM", "VRAM")
    assert src_ptrs.tolist() == [0x7000_0000 + slot * LO_PAGE for slot in (30, 31, 32, 33, 34)]
    assert dst_ptrs.tolist() == [0x9000_0000 + slot * LO_PAGE for slot in (5, 4, 3, 2, 1)]
    # What the generation server expects on top of main's count of its level-0 pages.
    destination = _chunk(dst.block_ids_per_layer_groups[0], dst.low_block_ids_per_layer_groups[0])
    assert lv.low_bytes(there, destination) == 5 * LO_PAGE
    still_in_level_0 = _chunk([4, 2, 9], [-1, -1, -1]), _recv([1, 2, 3], [-1, -1, -1])
    assert _fragments(*still_in_level_0, here, there) == []


@pytest.mark.parametrize(
    "src, dst, sentence",
    [
        (
            ([4, -1, 9], [-1, 30, -1]),
            ([1, 2, 3], [-1, -1, -1]),
            "request 12: block 1 of layer group 0 is in gpu.lo on the context server and the generation server "
            "prepared a page in gpu.hi for it (1 such blocks); a page is written only into the same level.",
        ),
        (
            ([4, 6, 9], [-1, -1, -1]),
            ([1, -1, -1], [-1, 5, 6]),
            "block 1 of layer group 0 is in gpu.hi on the context server and the generation server prepared a "
            "page in gpu.lo for it (2 such blocks)",
        ),
        (
            ([4, -1], [-1, 3]),
            ([1, 2, 3], [-1, -1, -1]),
            "the block tables of layer group 0 differ in length",
        ),
    ],
)
def test_a_block_that_cannot_go_into_the_same_level_fails_the_request(src, dst, sentence):
    with pytest.raises(ValueError) as error:
        _fragments(_chunk(*src), _recv(*dst), _pools(), _pools())
    assert sentence in str(error.value)


def test_the_first_contact_compares_what_makes_a_page_usable():
    # Nothing configured on either side: main.
    lv.validate_levels_aligned(_rank_info(), _rank_info())
    # Another pool address or slot count (another gpu.lo share) is the peer's own business.
    lv.validate_levels_aligned(_rank_info(_pools()), _rank_info(_pools(base=0x1234, slots=7)))
    with pytest.raises(ValueError) as error:
        lv.validate_levels_aligned(_rank_info(), _rank_info(_pools()))
    assert str(error.value).startswith(
        "cache levels are not aligned: this server has no low-precision GPU level (gpu.lo), the peer has gpu.lo "
        f"(layer group 0 in fp8rope, {LO_PAGE} bytes a page) and 1 ranks per request. Both servers must be "
        "configured alike"
    )
    for other in (
        _rank_info(_pools(low_format="nvfp4")),
        _rank_info(_pools(page=245_088)),
        _rank_info(_pools(), tp_size=4),
    ):
        with pytest.raises(ValueError, match="cache levels are not aligned"):
            lv.validate_levels_aligned(_rank_info(_pools()), other)


def test_the_level_list_names_the_gpu_lo_blocks_of_every_rank_that_holds_the_request():
    # Rank 1 has blocks 2 to 9 in gpu.lo; rank 0 left two of them in level 0. They exchange their lists.
    chunk = _chunk([0, 1] + [-1] * 8 + [10, 11, 12], [-1, -1, 0, 1, 2, 3, 4, 5, 6, 7, -1, -1, -1])
    assert lv.low_runs(_pools(), chunk) == {0: [2, 10]}
    rank1 = SimpleNamespace(
        _low_pools=_pools(),
        _mapping=SimpleNamespace(enable_attention_dp=False, tp_rank=1),
        _ctx_need_tp_sync=True,
        _dist=SimpleNamespace(tp_allgather=lambda own: [(0, {0: [2, 8]}), own]),
    )
    blob = KvCacheTransceiverV2._level_list(rank1, chunk)
    assert blob.startswith(KV_LEVEL_LIST_MAGIC) and len(blob) < 40
    assert lv.decode_level_list(blob) == {0: {0: [2, 8]}, 1: {0: [2, 10]}}

    def manager(tp_rank, read_in_place=(0,)):
        from tensorrt_llm.runtime.kv_cache_manager_v2 import (
            AttentionLayerConfig,
            BufferConfig,
            CacheTier,
            GpuCacheTierConfig,
            KVCacheManagerConfig,
        )

        skip = [g for g in (0, 1) if g not in read_in_place]
        cfg = KVCacheManagerConfig(
            tokens_per_block=T,
            cache_tiers=[
                GpuCacheTierConfig(quota=8 << 20, transfer=[1]),
                GpuCacheTierConfig(quota=8 << 20, codec_index=0, skip_groups=skip),
            ],
            layers=[
                AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=1024)]),
                AttentionLayerConfig(layer_id=1, buffers=[BufferConfig(role="key", size=2048)]),
            ],
        )
        native = SimpleNamespace(
            init_config=cfg,
            cache_tier_list=[CacheTier.GPU_MEM, CacheTier.GPU_MEM],
            get_life_cycle_pool_group_indices=lambda level: [0, 0],
        )
        mapping = SimpleNamespace(enable_attention_dp=False, tp_rank=tp_rank)
        return SimpleNamespace(impl=native, tokens_per_block=T, mapping=mapping)

    def request(level_list):
        params = DisaggregatedParams(request_type="generation_only", opaque_state=level_list)
        return SimpleNamespace(py_disaggregated_params=params)

    def incoming(manager, request, first_block, history_len=13 * T - 5):
        return lv.incoming_in_place_blocks(manager, request, first_block, history_len)

    # Each generation rank reads the list of the context rank that writes to it, from its first missing block.
    assert incoming(manager(1), request(blob), 0) == [list(range(2, 10)), []]
    assert incoming(manager(0), request(blob), 5) == [[5, 6, 7], []]
    # Only full blocks of the history, of a layer group held in gpu.lo here, are named: a list of servers that
    # are not aligned names nothing the native reservation could not take (their first contact refuses the peer).
    assert incoming(manager(1), request(blob), 0, history_len=7 * T + 3) == [[2, 3, 4, 5, 6], []]
    assert incoming(manager(1, read_in_place=()), request(blob), 0) == [[], []]
    assert incoming(manager(3), request(blob), 0) == [[], []]
    assert incoming(manager(0), request(None), 0) is None  # no list: as on main


def _answer(blob: bytes) -> DisaggregatedParams:
    return DisaggregatedParams(
        request_type="context_only",
        first_gen_tokens=[7],
        ctx_request_id=5,
        opaque_state=blob,
        ctx_dp_rank=0,
        ctx_info_endpoint="tcp://127.0.0.1:7001",
    )


def test_the_level_list_travels_in_opaque_state_through_the_proxy_protocol():
    from tensorrt_llm.serve import openai_protocol as protocol

    blob = lv.encode_level_list({0: {0: [8, 137]}})
    wire = protocol.to_disaggregated_params(_answer(blob))
    assert base64.b64decode(wire.encoded_opaque_state) == blob
    wire = type(wire).model_validate_json(wire.model_dump_json())  # the JSON the proxy forwards
    arrived = protocol.to_llm_disaggregated_params(wire)
    assert arrived.opaque_state == blob
    # The native parameters, which parse an opaque state as the C++ transceiver's, never get the list.
    arrived.request_type = "generation_only"
    assert arrived.get_context_phase_params().opaque_state is None


def test_the_level_list_travels_in_opaque_state_through_the_grpc_interface():
    pytest.importorskip("grpc", reason="gRPC runtime not installed")
    pytest.importorskip("grpc_health", reason="gRPC health runtime not installed")
    from tensorrt_llm.grpc.openengine import disagg as oe_disagg
    from tensorrt_llm.grpc.openengine.bindings import generation_pb2

    blob = lv.encode_level_list({0: {0: [8, 137]}})
    response = oe_disagg.prefill_ready_response("req", _answer(blob), "NIXL")
    handoff = generation_pb2.GenerateResponse.FromString(response.SerializeToString())
    follow_up = generation_pb2.GenerateRequest()
    follow_up.kv.session.CopyFrom(handoff.prefill_ready.kv_session)
    assert oe_disagg.disaggregated_params_from_request(follow_up).opaque_state == blob


def test_what_gpu_lo_cannot_serve_is_refused_at_start_up_or_when_a_request_arrives():
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._low_pools = _pools()
    transceiver._mapping = SimpleNamespace(pp_size=1, cp_size=1)
    transceiver._kv_cache_manager = MagicMock(enable_block_reuse=False)
    with pytest.raises(ValueError, match="not supported with a low-precision GPU level"):
        config = CacheTransceiverConfig(backend="NIXL", enable_pipelined_transfer=True)
        transceiver._resolve_pipelined_transfer(config)
    params = DisaggregatedParams(request_type="context_only")
    request = SimpleNamespace(py_disaggregated_params=params)
    assert transceiver.level_method_refusal(request) is None  # the default order: context first
    params.schedule_style = DisaggScheduleStyle.GENERATION_FIRST
    assert "needs schedule_style 'context_first'" in transceiver.level_method_refusal(request)
    # The pairing is per TP rank: pipeline and context parallelism are refused when a rank describes itself.
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheTier, GpuCacheTierConfig

    for pp_size, cp_size in ((2, 1), (1, 2)):
        manager = MagicMock(spec=KVCacheManagerV2, low_level_format="fp8rope")
        manager.impl = SimpleNamespace(
            init_config=SimpleNamespace(
                cache_tiers=[
                    GpuCacheTierConfig(quota=8 << 20, transfer=[1]),
                    GpuCacheTierConfig(quota=8 << 20, codec_index=0),
                ]
            ),
            cache_tier_list=[CacheTier.GPU_MEM, CacheTier.GPU_MEM],
        )
        manager.mapping = SimpleNamespace(pp_size=pp_size, cp_size=cp_size)
        with pytest.raises(ValueError, match="needs pipeline_parallel_size 1 and no context"):
            lv.describe_low_pools(manager)


def test_malformed_level_list_runs_raise_value_error():
    from types import SimpleNamespace

    from tensorrt_llm._torch.disaggregation.resource.levels import (
        encode_level_list,
        incoming_in_place_blocks,
    )
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        AttentionLayerConfig,
        BufferConfig,
        CacheTier,
        GpuCacheTierConfig,
        KVCacheManagerConfig,
    )

    cfg = KVCacheManagerConfig(
        tokens_per_block=32,
        cache_tiers=[
            GpuCacheTierConfig(quota=8 << 20, transfer=[1]),
            GpuCacheTierConfig(quota=8 << 20, codec_index=0),
        ],
        layers=[AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=1024)])],
    )
    mgr = SimpleNamespace(
        impl=SimpleNamespace(
            init_config=cfg,
            cache_tier_list=[CacheTier.GPU_MEM, CacheTier.GPU_MEM],
            get_life_cycle_pool_group_indices=lambda lv: [0],
        ),
        tokens_per_block=32,
        mapping=SimpleNamespace(enable_attention_dp=False, tp_rank=0),
    )
    bad_odd = SimpleNamespace(
        py_disaggregated_params=SimpleNamespace(opaque_state=encode_level_list({0: {0: [0, 2, 4]}}))
    )
    with pytest.raises(ValueError, match="even run bounds"):
        incoming_in_place_blocks(mgr, bad_odd, 0, 128)
    bad_overlap = SimpleNamespace(
        py_disaggregated_params=SimpleNamespace(
            opaque_state=encode_level_list({0: {0: [0, 3, 2, 4]}})
        )
    )
    with pytest.raises(ValueError, match="Malformed KV level list range"):
        incoming_in_place_blocks(mgr, bad_overlap, 0, 128)


def test_asymmetric_low_level_tables_are_rejected_in_both_directions():
    with pytest.raises(ValueError, match="asymmetric low-level block tables"):
        _fragments(_chunk([4, -1], [-1, 30]), _recv([1, 2], None), _pools(), _pools())
    with pytest.raises(ValueError, match="asymmetric low-level block tables"):
        _fragments(_chunk([4, 5], None), _recv([1, -1], [-1, 5]), _pools(), _pools())


def test_zmq_encode_result_handoff_preserves_kv_level_list():
    pytest.importorskip("tensorrt_llm.contracts.engine.v1._generated")
    from tensorrt_llm.executor.zmq_wire.disagg_codec import encode_result_handoff

    blob = lv.encode_level_list({0: {0: [2, 10]}})
    result = SimpleNamespace(
        signed_handoff=None,
        context_phase_params=SimpleNamespace(
            req_id=42,
            disagg_info_endpoint="tcp://127.0.0.1:9",
            ctx_dp_rank=None,
            opaque_state=b"",
            first_gen_tokens=[7],
        ),
        kv_level_list=blob,
        first_gen_log_probs=None,
    )
    signed = encode_result_handoff(result, 42)
    assert bytes(signed.handoff.opaque_state) == blob

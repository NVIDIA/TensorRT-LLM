# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels in the KV transfer of disaggregated serving: the messages, the pairing, the refusals.

No GPU and no manager here: the level table, the gpu.lo block tables and the level list as plain data, the
real ``Sender`` pairing function on them, and the two carriers of the context server's answer (the proxy's
protocol and the gRPC interface). The tests on real managers and real transceivers are in
``_torch/pyexecutor/kv_cache/test_level_mix_disagg.py``.

- With nothing configured the two messages carry exactly main's keys.
- A block in level 0 is paired with a level-0 slot, a block in gpu.lo with a gpu.lo slot; the bytes of each
  are counted with the level's own page size; a block in different levels on the two sides is an error.
- Two servers whose levels differ are refused with a sentence that names the difference.
- The level list reaches the generation server through both carriers, and the native hand-over parameters
  never get it.
"""

import base64
from types import SimpleNamespace

import msgpack
import numpy as np
import pytest

from tensorrt_llm._torch.disaggregation.base import CacheKind, TokenRange
from tensorrt_llm._torch.disaggregation.native.extent import Chunk
from tensorrt_llm._torch.disaggregation.native.mixers.attention.spec import AttentionInfo
from tensorrt_llm._torch.disaggregation.native.rank_info import (
    NATIVE_TRANSFER_PROTOCOL_VERSION,
    RankInfo,
)
from tensorrt_llm._torch.disaggregation.native.transfer import RecvReqInfo, Sender
from tensorrt_llm._torch.disaggregation.resource import levels as lv
from tensorrt_llm._torch.disaggregation.resource.page import PhysicalPool
from tensorrt_llm._torch.disaggregation.transceiver import (
    _chunk_bytes_by_kind,
    _levels_of,
    _low_level_bytes,
)
from tensorrt_llm.disaggregated_params import KV_LEVEL_LIST_MAGIC, DisaggregatedParams

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def switch_off(monkeypatch):
    """Every test starts with the process-wide level-mix switch off, as a server with nothing configured."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_switch import LEVEL_MIX_ENV

    monkeypatch.delenv(LEVEL_MIX_ENV, raising=False)


T = 32  # tokens per block
HI_PAGE, LO_PAGE = 1_526_400, 967_296  # one page of a block in level 0 and in gpu.lo (bytes)


def _table(**changes) -> lv.LevelTable:
    fields = dict(
        names=["gpu.hi", "gpu.lo", "host.lo"],
        in_place_level=1,
        tokens_per_block=T,
        method="first_last_n",
        method_params={"first_n": 256, "last_n": 256},
        block_reuse=True,
        tp_size_per_dp_group=1,
        low_pools=[
            lv.LowPool(
                layer_group_id=0,
                global_layer_ids=[0, 1],
                pool=PhysicalPool(base_address=0x7000_0000, slot_bytes=LO_PAGE, num_slots=64),
                format="fp8rope",
            )
        ],
    )
    fields.update(changes)
    return lv.LevelTable(**fields)


def _rank_info(levels=None) -> RankInfo:
    return RankInfo(
        instance_name="ctx",
        instance_rank=0,
        tp_size=1,
        tp_rank=0,
        pp_size=1,
        pp_rank=0,
        layer_num_per_pp=[2],
        sender_endpoints=["tcp://127.0.0.1:1"],
        self_endpoint="tcp://127.0.0.1:2",
        transfer_engine_info=b"agent",
        attention=AttentionInfo(1, T, 576, 1, False, True),
        levels=levels,
    )


def _recv(block_ids, low_block_ids=None) -> RecvReqInfo:
    return RecvReqInfo(
        sender_req_id=11,
        instance_name="gen",
        instance_rank=0,
        block_ids_per_layer_groups=[np.asarray(block_ids, dtype=np.int64)],
        unique_rid=12,
        low_block_ids_per_layer_groups=(
            None if low_block_ids is None else [np.asarray(low_block_ids, dtype=np.int64)]
        ),
    )


def _chunk(block_ids, low_block_ids=None) -> Chunk:
    block_ids = np.asarray(block_ids, dtype=np.int64)
    return Chunk(
        block_ids_per_layer_groups=[block_ids],
        kind_per_layer_group=[CacheKind.PAGED],
        token_range=TokenRange(start=0, end=block_ids.size * T),
        is_last=True,
        low_block_ids_per_layer_groups=(
            None if low_block_ids is None else [np.asarray(low_block_ids, dtype=np.int64)]
        ),
    )


def _fragments(src: Chunk, dst: RecvReqInfo, here=None, there=None):
    """The real pairing function of the sender on plain tables."""
    sender = SimpleNamespace(
        _registrar=SimpleNamespace(
            self_rank_info=SimpleNamespace(levels=here),
            self_extractor=SimpleNamespace(page_table=SimpleNamespace(tokens_per_block=T)),
        )
    )
    task = SimpleNamespace(_chunk=src, _unique_rid=12)
    return Sender._low_level_fragments(sender, task, dst, SimpleNamespace(levels=there))


# ---- nothing configured: the messages of main ----


def test_without_levels_the_messages_carry_mains_keys():
    info = _rank_info()
    packed = msgpack.unpackb(info.to_bytes(), strict_map_key=False)
    # The fields of main's RankInfo at this commit, in its order; "present only when used" fields are absent.
    assert list(packed) == [
        "instance_name",
        "instance_rank",
        "tp_size",
        "tp_rank",
        "pp_size",
        "pp_rank",
        "layer_num_per_pp",
        "sender_endpoints",
        "self_endpoint",
        "transfer_engine_info",
        "dp_size",
        "dp_rank",
        "cp_size",
        "cp_rank",
        "device_id",
        "attention",
        "aux_meta",
        "page_table",
        "bounded_replay_on_generation",
        "protocol_version",
        "num_draft_layers",
    ]
    assert NATIVE_TRANSFER_PROTOCOL_VERSION == 4 and packed["protocol_version"] == 4
    assert RankInfo.from_bytes(info.to_bytes()).levels is None

    request = _recv([3, -1, 5])
    packed = msgpack.unpackb(request.to_bytes(), raw=False)
    assert list(packed) == [
        "sender_req_id",
        "instance_name",
        "instance_rank",
        "block_ids_per_layer_groups",
        "unique_rid",
        "dst_start_token",
        "aux_slot",
        "slice_id",
        "context_first",
    ]
    assert RecvReqInfo.from_bytes(request.to_bytes()).low_block_ids_per_layer_groups is None
    # No level tables on either side: the pairing function adds nothing.
    assert _fragments(_chunk([4, 2, 9]), request) == []
    # Main's byte count of a chunk is main's function, with main's two arguments.
    page_table = SimpleNamespace(layer_groups=[SimpleNamespace(kind=CacheKind.PAGED, pool_views=[])])
    assert _chunk_bytes_by_kind(page_table, _chunk([4, 2, 9])) == (0, 0)
    assert _levels_of(SimpleNamespace()) is None  # the switch is off: nothing of a transceiver is read


# ---- the level table and the gpu.lo tables on the wire ----


def test_level_table_and_low_block_table_round_trip():
    info = _rank_info(_table())
    packed = msgpack.unpackb(info.to_bytes(), strict_map_key=False)
    assert list(packed)[-1] == "levels"
    assert packed["levels"]["low_pools"][0] == {
        "layer_group_id": 0,
        "global_layer_ids": [0, 1],
        "pool": {
            "base_address": 0x7000_0000,
            "slot_bytes": LO_PAGE,
            "num_slots": 64,
            "slot_stride_bytes": LO_PAGE,
            "memory_type": "VRAM",
        },
        "format": "fp8rope",
    }
    back = RankInfo.from_bytes(info.to_bytes())
    assert back.levels == _table()
    lv.validate_levels_aligned(_table(), back.levels)

    request = _recv([3, -1, -1, 5], [-1, 8, 6, -1])
    back = RecvReqInfo.from_bytes(request.to_bytes())
    assert back.low_block_ids_per_layer_groups[0].tolist() == [-1, 8, 6, -1]
    assert back.block_ids_per_layer_groups[0].tolist() == [3, -1, -1, 5]


# ---- pairing, writing and counting per level ----


def test_each_level_is_paired_with_the_same_level_and_counted_with_its_own_page_size():
    here = _table()
    there = _table(
        low_pools=[
            lv.LowPool(0, [0, 1], PhysicalPool(base_address=0x9000_0000, slot_bytes=LO_PAGE, num_slots=64), "fp8rope")
        ]
    )
    # Ten blocks: 0, 1 and 7, 8, 9 in level 0, blocks 2 to 6 in gpu.lo on the context server. The
    # generation server has blocks 0 and 1 already (-1 in both of its tables).
    src = _chunk([4, 2, -1, -1, -1, -1, -1, 9, 0, 7], [-1, -1, 30, 31, 32, 33, 34, -1, -1, -1])
    dst = _recv([-1, -1, -1, -1, -1, -1, -1, 12, 3, 8], [-1, -1, 5, 4, 3, 2, 1, -1, -1, -1])
    # Level 0 is paired by main's rule on main's tables: gpu.lo blocks are holes there.
    assert Sender._paired_ordinals(src.block_ids_per_layer_groups[0], dst.block_ids_per_layer_groups[0]).tolist() == [
        7,
        8,
        9,
    ]
    ((src_ptrs, dst_ptrs, page_bytes, memory_types),) = _fragments(src, dst, here, there)
    assert page_bytes == LO_PAGE and memory_types == ("VRAM", "VRAM")
    assert src_ptrs.tolist() == [0x7000_0000 + slot * LO_PAGE for slot in (30, 31, 32, 33, 34)]
    assert dst_ptrs.tolist() == [0x9000_0000 + slot * LO_PAGE for slot in (5, 4, 3, 2, 1)]
    # What the generation server expects on top of main's count of its level-0 pages: five gpu.lo pages
    # of 967,296 bytes.
    destination = _chunk(dst.block_ids_per_layer_groups[0], dst.low_block_ids_per_layer_groups[0])
    assert _low_level_bytes(there, destination) == 5 * LO_PAGE
    # A block the context server still has in level 0 goes level 0 -> level 0; nothing is paired in gpu.lo.
    assert _fragments(_chunk([4, 2, 9], [-1, -1, -1]), _recv([1, 2, 3], [-1, -1, -1]), here, there) == []


@pytest.mark.parametrize(
    "src, dst, sentence",
    [
        (
            ([4, -1, 9], [-1, 30, -1]),
            ([1, 2, 3], [-1, -1, -1]),
            "request 12: block 1 of layer group 0 is in gpu.lo on the context server and the generation server "
            "prepared a page in gpu.hi for it (1 such blocks). A page is written only into the same cache "
            "level of the peer, as it is; the hand-over of this request fails.",
        ),
        (
            ([4, 6, 9], [-1, -1, -1]),
            ([1, -1, -1], [-1, 5, 6]),
            "request 12: block 1 of layer group 0 is in gpu.hi on the context server and the generation server "
            "prepared a page in gpu.lo for it (2 such blocks).",
        ),
    ],
)
def test_a_block_in_different_levels_on_the_two_sides_fails_the_request(src, dst, sentence):
    with pytest.raises(ValueError) as error:
        _fragments(_chunk(*src), _recv(*dst), _table(), _table())
    assert sentence in str(error.value)


def test_missing_or_short_gpu_lo_tables_fail_the_request():
    with pytest.raises(ValueError, match="the gpu.lo block table is missing on the generation server"):
        _fragments(_chunk([4, -1], [-1, 3]), _recv([1, 2]), _table(), _table())
    with pytest.raises(ValueError, match="positional block tables of layer group 0 differ in length"):
        _fragments(_chunk([4, -1], [-1, 3]), _recv([1, 2, 3], [-1, -1, -1]), _table(), _table())
    # A peer that is not aligned is refused here as at first contact.
    with pytest.raises(ValueError, match="the peer has no low-precision GPU level"):
        _fragments(_chunk([4, -1], [-1, 3]), _recv([1, 2]), _table(), None)


# ---- aligned or refused ----


@pytest.mark.parametrize(
    "change, sentence",
    [
        (dict(names=["gpu.hi", "gpu.lo"]), "the list of cache levels is ['gpu.hi', 'gpu.lo', 'host.lo'] here and"),
        (dict(tokens_per_block=128), "tokens per block is 32 here and 128 on the peer"),
        (dict(method="age_out", method_params={}), "the level method is 'first_last_n' here and 'age_out' on the peer"),
        (
            dict(method_params={"first_n": 1024, "last_n": 256}),
            "parameter 'first_n' of the level method 'first_last_n' is 256 here and 1024 on the peer",
        ),
        (dict(block_reuse=False), "block reuse is True here and False on the peer"),
        (dict(tp_size_per_dp_group=4), "the number of ranks that hold one request"),
        (dict(low_pools=[]), "the layer groups held in gpu.lo is [0] here and [] on the peer"),
        (
            dict(low_pools=[lv.LowPool(0, [0, 1], PhysicalPool(1, LO_PAGE, 8), "nvfp4")]),
            "the low-precision format of layer group 0 is 'fp8rope' here and 'nvfp4' on the peer",
        ),
        (
            dict(low_pools=[lv.LowPool(0, [0, 1], PhysicalPool(1, 245_088, 8), "fp8rope")]),
            "the gpu.lo page size (bytes) of layer group 0 is 967296 here and 245088 on the peer",
        ),
    ],
)
def test_servers_whose_levels_differ_are_refused_with_the_difference(change, sentence):
    with pytest.raises(ValueError) as error:
        lv.validate_levels_aligned(_table(), _table(**change))
    message = str(error.value)
    assert message.startswith("cache levels are not aligned: ") and sentence in message
    assert "must be configured with the same level method" in message


def test_a_peer_without_gpu_lo_is_not_aligned_and_the_sentence_names_block_reuse():
    lv.validate_levels_aligned(None, None)  # nothing configured on either side: main
    lv.validate_levels_aligned(_table(), _table())
    # A different pool address or slot count is the peer's own business.
    lv.validate_levels_aligned(
        _table(), _table(low_pools=[lv.LowPool(0, [0, 1], PhysicalPool(0x1234, LO_PAGE, 7), "fp8rope")])
    )
    with pytest.raises(ValueError) as error:
        lv.validate_levels_aligned(_table(), None)
    assert (
        "cache levels are not aligned: the peer has no low-precision GPU level (gpu.lo) and this server has one."
        in str(error.value)
    )
    assert "block reuse on (enable_block_reuse with block_reuse_config.policy 'all_reusable')" in str(error.value)
    with pytest.raises(ValueError, match="this server has no low-precision GPU level \\(gpu.lo\\) and its peer has one"):
        lv.validate_levels_aligned(None, _table())


# ---- the level list ----


def _levels(blocks=146, first=8, last=137) -> np.ndarray:
    level = np.zeros(blocks, dtype=np.int8)
    level[first:last] = 1
    return level


def test_the_level_list_is_small_and_round_trips_per_rank():
    hi, lo = np.arange(146), np.full(146, -1)
    hi[8:137], lo[8:137] = -1, np.arange(129)
    own = lv.snapshot_levels(_table(), [hi], [lo])
    assert own[0].tolist() == _levels().tolist()
    blob = lv.encode_level_list({0: own, 1: {0: _levels(last=120)}})
    assert blob.startswith(KV_LEVEL_LIST_MAGIC) and len(blob) < 100
    back = lv.decode_level_list(blob)
    assert sorted(back) == [0, 1]
    assert back[0][0].tolist() == _levels().tolist() and back[1][0].tolist() == _levels(last=120).tolist()
    with pytest.raises(ValueError, match="is not a level list"):
        lv.decode_level_list(b"something else")


def test_every_rank_that_holds_the_request_gives_its_list():
    """Without attention DP every TP rank holds the request with pages of its own: the ranks exchange their
    lists at the snapshot, and the answer carries one per rank. With attention DP (or one rank) the list of
    the rank that prefilled is the only one, and nothing is exchanged."""
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

    hi, lo = np.arange(13), np.full(13, -1)
    hi[2:10], lo[2:10] = -1, np.arange(8)
    chunk = _chunk(hi, lo)
    other = {0: _levels(13, 2, 8)}  # rank 0 left two more blocks in level 0

    def gather(obj):
        return [(0, other), obj]

    rank1 = SimpleNamespace(
        _levels=_table(tp_size_per_dp_group=2),
        _mapping=SimpleNamespace(enable_attention_dp=False, tp_rank=1),
        _ctx_need_tp_sync=True,
        _dist=SimpleNamespace(tp_allgather=gather),
    )
    per_rank = lv.decode_level_list(KvCacheTransceiverV2._level_list(rank1, chunk))
    assert sorted(per_rank) == [0, 1]
    assert per_rank[0][0].tolist() == _levels(13, 2, 8).tolist()
    assert per_rank[1][0].tolist() == _levels(13, 2, 10).tolist()
    # Each generation rank reads the list of the context rank that writes to it.
    for rank in (0, 1):
        manager = SimpleNamespace(mapping=SimpleNamespace(enable_attention_dp=False, tp_rank=rank))
        params = DisaggregatedParams(request_type="generation_only", opaque_state=lv.encode_level_list(per_rank))
        own = lv.incoming_levels(manager, SimpleNamespace(py_disaggregated_params=params))
        assert own[0].tolist() == per_rank[rank][0].tolist()

    def never(obj):
        raise AssertionError("one rank holds the request: nothing is exchanged")

    alone = SimpleNamespace(
        _levels=_table(),
        _mapping=SimpleNamespace(enable_attention_dp=True, tp_rank=3),
        _ctx_need_tp_sync=False,
        _dist=SimpleNamespace(tp_allgather=never),
    )
    per_rank = lv.decode_level_list(KvCacheTransceiverV2._level_list(alone, chunk))
    assert sorted(per_rank) == [0] and per_rank[0][0].tolist() == _levels(13, 2, 10).tolist()


def test_an_incoming_request_that_can_never_fit_gpu_lo_is_refused_with_the_sentence():
    def manager(slots, in_place=1):
        native = SimpleNamespace(
            read_in_place_level=in_place,
            is_read_in_place_layer_group=lambda group: group == 0,
            get_life_cycle_pool_group_indices=lambda level: [0],
            get_storage_statistics=lambda level: [SimpleNamespace(total=slots)],
        )
        mapping = SimpleNamespace(enable_attention_dp=True, tp_rank=2)
        return SimpleNamespace(impl=native, tokens_per_block=T, mapping=mapping)

    def request(level_list, tokens=13 * T - 5):
        params = DisaggregatedParams(request_type="generation_only", opaque_state=level_list)
        return SimpleNamespace(prompt_len=tokens, py_disaggregated_params=params)

    eight_low = lv.encode_level_list({0: {0: _levels(13, 2, 10)}})
    assert lv.incoming_refusal(manager(8), request(eight_low)) is None  # fits: "no room now" is not a refusal
    assert lv.incoming_refusal(manager(5), request(eight_low)) == (
        "The request cannot be received: 8 blocks of its prompt arrive in the low-precision GPU level "
        "(gpu.lo), which holds 5 blocks of layer group 0 on this server (kv_cache_config.level_mix sets its "
        "share of the KV cache budget)."
    )
    # A server without that level (or a list of another level): the servers are not aligned.
    for server in (manager(64, in_place=None), manager(64, in_place=2)):
        assert lv.incoming_refusal(server, request(eight_low)).startswith(
            "The request cannot be received: 8 blocks of layer group 0 arrive in a low-precision GPU level "
            "this server does not hold that layer group in."
        )
    # A list of another prompt, and no list at all.
    assert "has 13 blocks for layer group 0 and the prompt has 20 blocks of 32 tokens here" in lv.incoming_refusal(
        manager(64), request(eight_low, tokens=20 * T)
    )
    assert lv.incoming_refusal(manager(1), request(None)) is None
    assert lv.incoming_in_place_blocks(manager(1), request(None), 0) is None


def test_levels_are_described_for_one_pipeline_stage_only(monkeypatch):
    """A rank hands its pages to the rank at the same TP position; pipeline or context parallelism with cache
    levels is refused when the rank describes itself (the transceiver's start-up)."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_switch import LEVEL_MIX_ENV

    def manager(pp_size, cp_size):
        return SimpleNamespace(
            _level_mix=object(),
            impl=SimpleNamespace(read_in_place_level=1),
            mapping=SimpleNamespace(pp_size=pp_size, cp_size=cp_size),
        )

    # The switch off: nothing is read of the manager, whatever it is.
    monkeypatch.delenv(LEVEL_MIX_ENV, raising=False)
    assert lv.describe_levels(object(), None) is None
    monkeypatch.setenv(LEVEL_MIX_ENV, "first_last_n:64:64")
    # The switch on and a manager without a low GPU level (a draft manager, a narrowed mode): nothing.
    assert lv.describe_levels(SimpleNamespace(_level_mix=None, impl=SimpleNamespace()), None) is None
    plain = SimpleNamespace(_level_mix=object(), impl=SimpleNamespace(read_in_place_level=None))
    assert lv.describe_levels(plain, None) is None
    for pp_size, cp_size in ((2, 1), (1, 2)):
        with pytest.raises(ValueError, match="needs pipeline_parallel_size 1 and no context parallelism"):
            lv.describe_levels(manager(pp_size, cp_size), None)


def _answer(blob: bytes) -> DisaggregatedParams:
    """The hand-over parameters of a context server's answer that carries a level list."""
    return DisaggregatedParams(
        request_type="context_only",
        first_gen_tokens=[7],
        ctx_request_id=5,
        opaque_state=blob,
        ctx_dp_rank=0,
        ctx_info_endpoint="tcp://127.0.0.1:7001",
    )


def test_the_level_list_travels_in_opaque_state_through_the_proxy_protocol():
    from tensorrt_llm.serve.openai_protocol import to_disaggregated_params, to_llm_disaggregated_params

    blob = lv.encode_level_list({0: {0: _levels()}})
    answer = _answer(blob)
    # The proxy: the context server's answer as JSON, copied into the generation server's request.
    wire = to_disaggregated_params(answer)
    assert base64.b64decode(wire.encoded_opaque_state) == blob
    arrived = to_llm_disaggregated_params(type(wire).model_validate_json(wire.model_dump_json()))
    assert arrived.opaque_state == blob

    # The generation server reads the list from the Python parameters; the native hand-over parameters,
    # which parse an opaque state as the C++ transceiver's, get none.
    arrived.request_type = "generation_only"
    assert arrived.get_context_phase_params().opaque_state is None
    request = SimpleNamespace(py_disaggregated_params=arrived)
    manager = SimpleNamespace(mapping=SimpleNamespace(enable_attention_dp=False, tp_rank=0))
    assert lv.incoming_levels(manager, request)[0].tolist() == _levels().tolist()
    # A rank the context server holds no list for: the servers do not hold a request on the same ranks.
    other = SimpleNamespace(mapping=SimpleNamespace(enable_attention_dp=False, tp_rank=3))
    with pytest.raises(ValueError, match="names the ranks \\[0\\] and this is rank 3"):
        lv.incoming_levels(other, request)
    # No list (a context server with nothing configured, or main): every block arrives in level 0.
    plain = SimpleNamespace(py_disaggregated_params=DisaggregatedParams(request_type="generation_only"))
    assert lv.incoming_levels(manager, plain) is None


def test_the_level_list_travels_in_opaque_state_through_the_grpc_interface():
    """The hand-over in the attributes of the KV session of the gRPC interface."""
    pytest.importorskip("grpc", reason="gRPC runtime not installed")
    pytest.importorskip("grpc_health", reason="gRPC health runtime not installed")
    from tensorrt_llm.grpc.openengine import disagg as oe_disagg
    from tensorrt_llm.grpc.openengine.bindings import generation_pb2

    blob = lv.encode_level_list({0: {0: _levels()}})
    response = oe_disagg.prefill_ready_response("req", _answer(blob), "NIXL")
    handoff = generation_pb2.GenerateResponse.FromString(response.SerializeToString())
    follow_up = generation_pb2.GenerateRequest()
    follow_up.kv.session.CopyFrom(handoff.prefill_ready.kv_session)
    assert oe_disagg.disaggregated_params_from_request(follow_up).opaque_state == blob



# ---- generation-first scheduling: refused where the proxy's configuration holds the servers' arguments ----


def test_generation_first_with_a_level_method_is_refused_by_the_proxy_configuration():
    from tensorrt_llm.llmapi.disagg_utils import (
        CtxGenServerConfig,
        DisaggServerConfig,
        check_level_method_schedule,
    )

    def config(style, compression):
        other_args = {} if compression is None else {"kv_cache_compression_config": compression}
        servers = [CtxGenServerConfig(type=kind, other_args=dict(other_args)) for kind in ("ctx", "gen")]
        return DisaggServerConfig(server_configs=servers, schedule_style=style)

    method = {"algorithm": "first_last_n", "first_n": 256, "last_n": 256}
    check_level_method_schedule(config("context_first", method))  # the default order
    check_level_method_schedule(config("generation_first", None))  # no method: main
    # A compression algorithm that is not a level method keeps what main allows.
    check_level_method_schedule(config("generation_first", {"algorithm": "quantization_for_cold_page"}))
    with pytest.raises(ValueError) as error:
        check_level_method_schedule(config("generation_first", method))
    assert str(error.value).startswith(
        "schedule_style 'generation_first' is not supported with the level method 'first_last_n' "
        "(kv_cache_compression_config of a ctx server)"
    )

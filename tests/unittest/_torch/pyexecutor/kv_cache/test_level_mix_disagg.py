# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Disaggregated serving with cache levels, on real managers and the real sender / receiver objects.

Two ``DSACacheManagerV2`` built by the level method first N / last N (a low-precision GPU level, gpu.lo, read
in place) and two real ``KvCacheTransceiverV2`` over NIXL in one process, one rank each, as main's transfer
tests do (``tests/unittest/disaggregated/kv_transfer_harness.py``; its helpers are not imported, because the
harness needs the C++ transfer-agent binding at import and these tests also run on the Python agent). No model.

- Both servers describe their gpu.lo pool in the ``RankInfo`` and register it; a manager with nothing
  configured describes nothing.
- A request whose blocks sit in level 0 and in gpu.lo on the context server: its two source tables, the
  level list of its answer, the pairing level by level, the bytes counted with each level's page size, and
  after the transfer the SAME bytes in the SAME level on the generation server.
- From the snapshot until the request ends the level method moves none of its blocks: neither its own last
  pass nor a move another request asks for a page they share.
- Every refusal with its sentence: servers that are not aligned, a block in different levels on the two
  sides, an incoming request that can never fit, pipelined transfer and generation-first scheduling.

The generation side reserves a page in gpu.lo for an incoming block with a native call
(``kv_cache.resize_incoming``, notes: dcs/feat-disagg-native.md). Where the build does not have it yet, the
destination table of gpu.lo is built by hand: the gpu.lo slots of a second request of the generation-side
manager, which the transfer then overwrites.
"""

import dataclasses
import os
import time
import uuid

import numpy as np
import pytest
import torch
from test_level_method_interface import (  # noqa: F401  (clean_switch is an autouse fixture)
    METHOD,
    _built,
    _kv,
    _prefill_pass,
    clean_switch,
)
from test_level_mix_capacity import (
    BLOCK,
    LAYERS,
    _context_batch,
    _dsa_manager,
    _Pages,
    _prefill_chunk,
    _request,
    _scheduler,
)

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
from tensorrt_llm._torch.disaggregation.resource import levels as lv
from tensorrt_llm._torch.disaggregation.transceiver import _chunk_bytes_by_kind, _low_level_bytes
from tensorrt_llm._torch.kv_cache_compression.level_policy import ManagerLevelApi
from tensorrt_llm._torch.kv_cache_compression.level_policy.level_api import GPU_LO, TransferResult
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_switch
from tensorrt_llm._torch.pyexecutor.llm_request import (
    LlmRequest,
    LlmRequestState,
    LlmRequestType,
    SamplingConfig,
)
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import ScheduleAction
from tensorrt_llm._utils import is_sm_100f
from tensorrt_llm.disaggregated_params import DisaggregatedParams, DisaggScheduleStyle
from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(), reason="a CUDA GPU of the SM100 family is required"
)

FIRST_N = LAST_N = 64  # METHOD: the first two blocks and the last 64 committed tokens stay in level 0
PROMPT_TOKENS = 12 * BLOCK + 16  # 13 blocks, the last one partial
CHUNKS = (5 * BLOCK, 5 * BLOCK, 2 * BLOCK + 16)  # committed after each chunk: 160, 320, 400 tokens
LOW = list(range(2, 10))  # blocks in gpu.lo once every chunk's move ran: [2, (400 - 64) // 32)
HIGH = [0, 1, 10, 11, 12]


@pytest.fixture
def errors(monkeypatch):
    """The lines the package's logger was asked to write as errors and warnings."""
    from tensorrt_llm.logger import logger

    lines = []
    monkeypatch.setattr(logger, "error", lambda message, *args, **kwargs: lines.append(str(message)))
    monkeypatch.setattr(logger, "warning", lambda message, *args, **kwargs: lines.append(str(message)))
    return lines


@pytest.fixture(autouse=True)
def single_host_transport(monkeypatch):
    """Two transfer agents in one process on one GPU: UCX without cuda_ipc and on the loopback device (the
    setting of the repository's single-host runs), unless the environment says otherwise."""
    for name, value in (
        ("UCX_TLS", "^cuda_ipc,ib,gdr_copy"),
        ("UCX_NET_DEVICES", "lo"),
        ("UCX_MM_ERROR_HANDLING", "y"),
        ("TRTLLM_NIXL_NUM_THREADS", "1"),
    ):
        if name not in os.environ:
            monkeypatch.setenv(name, value)


class _OneRank:
    """The collectives of an instance with one rank."""

    rank = 0
    tp_size = pp_size = world_size = 1

    def broadcast(self, obj, root=0):
        return obj

    def allgather(self, obj):
        return [obj]

    def pp_allgather(self, obj):
        return [obj]

    def tp_allgather(self, obj, **_):
        return [obj]

    def cp_allgather(self, obj, **_):
        return [obj]

    def tp_cp_allgather_int64(self, values):
        return np.asarray([values], dtype=np.int64)


def _transceiver(manager, **fields):
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

    return KvCacheTransceiverV2(
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1, enable_attention_dp=False),
        dist=_OneRank(),
        kv_cache_manager=manager,
        cache_transceiver_config=CacheTransceiverConfig(
            backend="NIXL", transceiver_runtime="PYTHON", max_tokens_in_buffer=512, **fields
        ),
    )


def get_ctx_info_endpoint(transceiver):
    """The address of the context server's rank information, as its answer carries it."""
    return transceiver.get_disaggregated_params()["ctx_info_endpoint"][0]


def _server(kv_cache_config=None, method=METHOD, **manager_options):
    """A manager built by a level method, and the method bound to it as the executor binds it."""
    _, built, manager = _built(_kv() if kv_cache_config is None else kv_cache_config, method, **manager_options)
    built.bind_kv_cache_managers(manager)
    return built, manager


def _disagg_request(request_id, tokens, kind, **params):
    request = LlmRequest(
        request_id=request_id,
        max_new_tokens=1,
        input_tokens=tokens,
        sampling_config=SamplingConfig(1),
        is_streaming=False,
        llm_request_type=kind,
    )
    request.py_disaggregated_params = DisaggregatedParams(**params)
    return request


def _context_request(request_id, tokens, unique_rid):
    return _disagg_request(
        request_id,
        tokens,
        LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY,
        request_type="context_only",
        disagg_request_id=unique_rid,
    )


def _generation_request(request_id, tokens, unique_rid, context_request_id, endpoint, level_list=None):
    return _disagg_request(
        request_id,
        tokens,
        LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY,
        request_type="generation_only",
        ctx_request_id=context_request_id,
        ctx_dp_rank=0,
        ctx_info_endpoint=endpoint,
        disagg_request_id=unique_rid,
        opaque_state=level_list,
    )


def _prefill(manager, method, request, pages, chunks=CHUNKS):
    """Prefill ``request`` chunk by chunk with the method's move after every chunk, the last one included."""
    for chunk in chunks:
        _prefill_pass(manager, method, request, chunk, write=pages.write_new_blocks)
    request.add_new_token(7, 0)  # the first generated token


def _block_levels(manager, request):
    return np.asarray(ManagerLevelApi(manager).blocks(request).level).tolist()


class _Raw:
    """Device memory at an address, for ``torch.as_tensor``."""

    def __init__(self, address, nbytes):
        self.__cuda_array_interface__ = {
            "shape": (int(nbytes),),
            "typestr": "|u1",
            "data": (int(address), False),
            "version": 3,
            "strides": None,
        }


def _low_page(pool, slot):
    """The bytes of one gpu.lo page as they are in the pool (a view)."""
    address = pool.pool.base_address + int(slot) * pool.pool.slot_stride_bytes
    return torch.as_tensor(_Raw(address, pool.pool.slot_bytes), device="cuda")


def _settle(context_tc, generation_tc, request, seconds=120):
    """Poll both sides until the generation request has left the transfer; returns its state."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if context_tc is not None:
            context_tc.check_context_transfer_status(0, mark_complete=True)
        generation_tc.check_gen_transfer_status(0)
        if request.state != LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS:
            return request.state
        time.sleep(0.02)
    raise AssertionError(f"request {request.py_request_id} is still in transfer after {seconds} s")


def _shutdown(*objects):
    for item in objects:
        if item is None:
            continue
        try:
            item.shutdown()
        except Exception as error:  # a failed shutdown must not hide the test's own failure
            print(f"shutdown of {type(item).__name__} failed: {error}")


# ---- (1) the gpu.lo pool in the RankInfo ----


def test_rank_info_describes_the_gpu_lo_pool_and_nothing_without_a_method():
    _, manager = _server()
    plain = None
    try:
        native = manager.impl
        info = RankInfo.from_kv_cache_manager("ctx", manager, device_id=0)
        levels = info.levels
        assert levels is not None
        assert levels.names[:2] == ["gpu.hi", "gpu.lo"] and levels.in_place_level == native.read_in_place_level == 1
        assert levels.tokens_per_block == BLOCK and levels.block_reuse and levels.tp_size_per_dp_group == 1
        assert levels.method == "first_last_n"
        assert levels.method_params["first_n"] == FIRST_N and levels.method_params["last_n"] == LAST_N
        (pool,) = levels.low_pools
        group = pool.layer_group_id
        assert native.is_read_in_place_layer_group(group)
        level = CacheLevel(1)
        stats = native.get_storage_statistics(level)[native.get_life_cycle_pool_group_indices(level)[group]]
        assert pool.pool.base_address == int(native.get_in_place_pool_base_address(group))
        assert pool.pool.slot_bytes == pool.pool.slot_stride_bytes == int(native.get_in_place_page_bytes(group))
        assert pool.pool.num_slots == int(stats.total) > 0 and pool.pool.memory_type == "VRAM"
        assert pool.format == manager._level_mix_effective.low_format
        assert pool.global_layer_ids == list(range(LAYERS))
        # The two page sizes differ, which is why the levels are paired separately.
        hot = info.page_table.pool_groups[info.page_table.layer_groups[group].pool_group_idx]
        assert pool.pool.slot_bytes != sum(p.slot_bytes for p in hot.pools)
        back = RankInfo.from_bytes(info.to_bytes())
        assert back.levels == levels
        lv.validate_levels_aligned(levels, back.levels)

        # Nothing configured: no level table, and the message has no such field.
        level_mix_switch.apply_level_mix_config(None, reset=True)
        plain = _dsa_manager(kv_cache_config=_kv())
        import msgpack

        plain_info = RankInfo.from_kv_cache_manager("ctx", plain, device_id=0)
        assert plain_info.levels is None
        assert "levels" not in msgpack.unpackb(plain_info.to_bytes(), strict_map_key=False)
        with pytest.raises(ValueError, match="the peer has no low-precision GPU level"):
            lv.validate_levels_aligned(levels, plain_info.levels)
    finally:
        _shutdown(manager, plain)


# ---- (1) (3) (6): one request with blocks in both levels, end to end over NIXL ----


def test_a_request_in_both_levels_arrives_in_the_same_levels_with_the_same_bytes(
    monkeypatch, errors, record_property
):
    context_method, context = _server()
    generation_method, generation = _server()
    context_tc = generation_tc = None
    try:
        context_pages, generation_pages = _Pages(context, 1), _Pages(generation, 2)
        group = context_pages.group
        context_tc, generation_tc = _transceiver(context), _transceiver(generation)
        context_pool = context_tc._levels.low_pool(group)
        generation_pool = generation_tc._levels.low_pool(group)
        lo_page = context_pool.pool.slot_bytes
        assert generation_pool.pool.slot_bytes == lo_page

        # ---- the context server: prefill in three chunks; blocks 2..9 move to gpu.lo on the way ----
        unique_rid = uuid.uuid4().int & 0x7FFFFFFFFFFFFFFF
        prompt = list(range(1000, 1000 + PROMPT_TOKENS))
        source = _context_request(1, prompt, unique_rid)
        _prefill(context, context_method, source, context_pages)
        in_place = context_tc._levels.in_place_level
        expected_levels = [in_place if block in LOW else 0 for block in range(13)]
        assert _block_levels(context, source) == expected_levels
        cache = context.kv_cache_map[source.py_request_id]
        base = list(cache.get_base_page_indices(group))[:13]
        low = list(cache.get_in_place_page_indices(group))[:13]

        # ---- the snapshot: the two source tables, the hold, the level list of the answer ----
        context_tc.respond_and_send_async(source)
        assert source.state == LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS
        assert context._level_mix_handover == {source.py_request_id}
        chunk = context_tc._describe_local(source)
        assert chunk.block_ids_per_layer_groups[group].tolist() == base
        assert chunk.low_block_ids_per_layer_groups[group].tolist() == low
        assert [block for block in range(13) if low[block] >= 0] == LOW
        assert all((base[block] >= 0) != (low[block] >= 0) for block in range(13))  # one level per block
        level_list = source.py_kv_level_list
        decoded = lv.decode_level_list(level_list)  # one list: one rank holds the request
        assert list(decoded) == [0] and list(decoded[0]) == [group]
        assert decoded[0][group].tolist() == expected_levels
        # The answer carries it where the generation server reads it.
        assert source.create_response().result.kv_level_list == level_list
        low_bytes = [_low_page(context_pool, low[block]).clone() for block in LOW]

        # ---- the generation server: a second request of its own gives real gpu.lo slots ----
        donor = _request(50, list(range(5000, 5000 + PROMPT_TOKENS)))
        _prefill(generation, generation_method, donor, generation_pages)
        donor_low = list(generation.kv_cache_map[50].get_in_place_page_indices(group))[:13]
        assert [block for block in range(13) if donor_low[block] >= 0] == LOW
        for index, block in enumerate(LOW):  # other bytes before the transfer
            assert not torch.equal(_low_page(generation_pool, donor_low[block]), low_bytes[index])

        target = _generation_request(
            2, prompt, unique_rid, source.py_request_id, get_ctx_info_endpoint(context_tc), level_list
        )
        # The list reaches the request; which blocks arrive in gpu.lo.
        assert lv.incoming_in_place_blocks(generation, target, 0)[group] == LOW
        assert lv.incoming_refusal(generation, target) is None
        has_native_call = _has_resize_incoming()
        record_property("gpu_lo_destination", "resize_incoming" if has_native_call else "built by hand")
        if has_native_call:
            assert generation.prepare_disagg_gen_init(target)
            destination = generation_tc._describe_local(target)
        else:
            # Without the native call: level-0 pages for every block (main's allocation, the list set
            # aside), and the gpu.lo table built by hand from the donor's slots.
            target.py_disaggregated_params.opaque_state = None
            assert generation.prepare_disagg_gen_init(target)
            target.py_disaggregated_params.opaque_state = level_list
            real = generation_tc._describe_local(target)
            assert (real.block_ids_per_layer_groups[group] >= 0).all()
            assert (real.low_block_ids_per_layer_groups[group] == -1).all()
            hi_table = real.block_ids_per_layer_groups[group].copy()
            lo_table = np.full(13, -1, dtype=np.int64)
            hi_table[LOW], lo_table[LOW] = -1, np.asarray(donor_low)[LOW]
            hi_tables = list(real.block_ids_per_layer_groups)
            lo_tables = list(real.low_block_ids_per_layer_groups)
            hi_tables[group], lo_tables[group] = hi_table, lo_table
            destination = dataclasses.replace(
                real, block_ids_per_layer_groups=hi_tables, low_block_ids_per_layer_groups=lo_tables
            )
            monkeypatch.setattr(generation_tc, "_describe_local", lambda request: destination)
        target.context_current_position = target.prompt_len
        target.add_new_token(target.prompt_len, 0)
        hi_table = destination.block_ids_per_layer_groups[group]
        lo_table = destination.low_block_ids_per_layer_groups[group]
        assert [block for block in range(13) if lo_table[block] >= 0] == LOW
        assert [block for block in range(13) if hi_table[block] >= 0] == HIGH

        # What the generation server expects: each level with its own page size.
        hi_bytes = _chunk_bytes_by_kind(generation_tc._page_table, destination)[0]
        assert hi_bytes % len(HIGH) == 0 and hi_bytes // len(HIGH) != lo_page
        assert _low_level_bytes(generation_tc._levels, destination) == len(LOW) * lo_page
        expected = hi_bytes + len(LOW) * lo_page

        # What the context server writes.
        sender = context_tc._transfer_worker._sender
        build, written = sender._build_kv_write_meta, []

        def record(task, info):
            meta = build(task, info)
            written.append(meta)
            return meta

        monkeypatch.setattr(sender, "_build_kv_write_meta", record)

        # ---- the transfer ----
        generation_tc.request_and_receive_async(target)
        assert _settle(context_tc, generation_tc, target) == LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE, errors
        assert target.py_kv_transfer_verified is True
        (meta,) = written
        sizes = meta.sizes.tolist()
        assert sum(sizes) == expected
        assert sizes.count(lo_page) == len(LOW)  # eight whole gpu.lo pages
        src_low = [context_pool.pool.base_address + low[block] * lo_page for block in LOW]
        dst_low = [generation_pool.pool.base_address + int(lo_table[block]) * lo_page for block in LOW]
        positions = [index for index, size in enumerate(sizes) if size == lo_page]
        assert meta.src_ptrs[positions].tolist() == src_low and meta.dst_ptrs[positions].tolist() == dst_low
        torch.cuda.synchronize()

        # ---- the same bytes in the same level ----
        for index, block in enumerate(LOW):
            assert torch.equal(_low_page(context_pool, low[block]), low_bytes[index])  # the source is untouched
            assert torch.equal(_low_page(generation_pool, lo_table[block]), low_bytes[index]), block
        for block in HIGH:
            for layer, (latent, index_key) in enumerate(context_pages.written[source.py_request_id, block]):
                slot = int(hi_table[block])
                assert torch.equal(generation_pages.latent_page(slot, layer), latent), block
                assert torch.equal(generation_pages.index_page(slot, layer), index_key), block
        # Nothing moved on the context server while it waited, and nothing was converted: the levels of
        # the request are those of the snapshot.
        assert _block_levels(context, source) == expected_levels
        assert list(cache.get_base_page_indices(group))[:13] == base
        assert list(cache.get_in_place_page_indices(group))[:13] == low
        if has_native_call:
            assert _block_levels(generation, target)[:13] == expected_levels
        context.free_resources(source)
        assert not context._level_mix_handover
    finally:
        _shutdown(context_tc, generation_tc, context, generation)


def test_a_one_chunk_prompt_goes_level_0_to_level_0_and_a_byte_count_that_differs_fails(monkeypatch, errors):
    """A prompt of one chunk: the executor starts the hand-over before the method's step end of that pass,
    so every block is in level 0 at the snapshot. It goes as it is, level 0 to level 0 (the allocation of
    the generation server is the product's own: the list names no block for gpu.lo); the method's step end
    that follows moves nothing on the context server; the generation server's own method lowers the blocks
    afterwards. Then a second request of which the context server writes one page less than the generation
    server published: with cache levels the request fails."""
    context_method, context = _server()
    _, generation = _server()
    context_tc = generation_tc = None
    try:
        context_pages, generation_pages = _Pages(context, 6), _Pages(generation, 7)
        group = context_pages.group
        context_tc, generation_tc = _transceiver(context), _transceiver(generation)
        endpoint = get_ctx_info_endpoint(context_tc)

        def prefill_and_snapshot(request):
            """One pass: the chunk, the commit, the snapshot, and only then the method's step end."""
            _prefill_chunk(context, request, request.prompt_len)
            batch = _context_batch([request])
            context_method.prepare_resources(batch)
            context_pages.write_new_blocks(request.py_request_id)
            request.move_to_next_context_chunk()
            context.update_context_resources(batch)
            request.add_new_token(7, 0)
            context_tc.respond_and_send_async(request)
            context_method.update_resources(batch)
            torch.cuda.synchronize()

        def receive(request):
            assert generation.prepare_disagg_gen_init(request)
            request.context_current_position = request.prompt_len
            request.add_new_token(request.prompt_len, 0)
            generation_tc.request_and_receive_async(request)
            return _settle(context_tc, generation_tc, request)

        # ---- level 0 to level 0 ----
        unique_rid = uuid.uuid4().int & 0x7FFFFFFFFFFFFFFF
        prompt = list(range(1000, 1000 + PROMPT_TOKENS))
        source = _context_request(1, prompt, unique_rid)
        prefill_and_snapshot(source)
        assert _block_levels(context, source) == [0] * 13  # the step end after the snapshot moved nothing
        decoded = lv.decode_level_list(source.py_kv_level_list)
        assert decoded[0][group].tolist() == [0] * 13
        target = _generation_request(2, prompt, unique_rid, 1, endpoint, source.py_kv_level_list)
        assert lv.incoming_in_place_blocks(generation, target, 0)[group] == []
        assert receive(target) == LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE, errors
        assert target.py_kv_transfer_verified is True
        torch.cuda.synchronize()
        slots = list(generation.kv_cache_map[2].get_base_page_indices(group))[:13]
        for block in range(13):
            for layer, (latent, index_key) in enumerate(context_pages.written[1, block]):
                assert torch.equal(generation_pages.latent_page(slots[block], layer), latent), block
                assert torch.equal(generation_pages.index_page(slots[block], layer), index_key), block
        assert _block_levels(context, source) == [0] * 13
        # After the hand-over the generation server is an ordinary server: its method lowers the blocks.
        generation_tc.commit_blocks_for_reuse(target)
        api = ManagerLevelApi(generation)
        assert api.transfer({target: LOW}, GPU_LO) == {2: [TransferResult.MOVED] * len(LOW)}
        assert [block for block in range(13) if _block_levels(generation, target)[block] == 1] == LOW

        # ---- one page less is written than was published ----
        describe = context_tc._describe_local

        def one_page_missing(request):
            chunk = describe(request)
            if request.py_request_id == 3:
                chunk.block_ids_per_layer_groups[group][5] = -1
            return chunk

        monkeypatch.setattr(context_tc, "_describe_local", one_page_missing)
        unique_rid = uuid.uuid4().int & 0x7FFFFFFFFFFFFFFF
        prompt = list(range(6000, 6000 + PROMPT_TOKENS))
        source = _context_request(3, prompt, unique_rid)
        prefill_and_snapshot(source)
        target = _generation_request(4, prompt, unique_rid, 3, endpoint, source.py_kv_level_list)
        del errors[:]
        assert receive(target) == LlmRequestState.DISAGG_TRANS_ERROR
        text = "\n".join(errors)
        assert (
            "with cache levels (a level method with a low-precision GPU level) a hand-over whose written "
            "bytes do not equal the bytes of the pages this server published fails the request"
        ) in text, text
    finally:
        _shutdown(context_tc, generation_tc, context, generation)


def test_a_block_in_different_levels_on_the_two_sides_fails_the_request(errors):
    """The generation server prepared level-0 pages for blocks the context server has in gpu.lo (here: it
    allocated without a level list). Nothing is skipped: the hand-over fails with the sentence."""
    context_method, context = _server()
    _, generation = _server()
    context_tc = generation_tc = None
    try:
        context_pages = _Pages(context, 3)
        context_tc, generation_tc = _transceiver(context), _transceiver(generation)
        unique_rid = uuid.uuid4().int & 0x7FFFFFFFFFFFFFFF
        prompt = list(range(2000, 2000 + PROMPT_TOKENS))
        source = _context_request(1, prompt, unique_rid)
        _prefill(context, context_method, source, context_pages)
        context_tc.respond_and_send_async(source)
        target = _generation_request(2, prompt, unique_rid, 1, get_ctx_info_endpoint(context_tc))
        assert generation.prepare_disagg_gen_init(target)  # no list: every block in level 0
        target.context_current_position = target.prompt_len
        target.add_new_token(target.prompt_len, 0)
        generation_tc.request_and_receive_async(target)
        assert _settle(context_tc, generation_tc, target) == LlmRequestState.DISAGG_TRANS_ERROR
        text = "\n".join(errors)
        assert (
            f"request {unique_rid}: block 2 of layer group {context_pages.group} is in gpu.lo on the context "
            "server and the generation server prepared a page in gpu.hi for it (8 such blocks). A page is "
            "written only into the same cache level of the peer, as it is; the hand-over of this request fails."
        ) in text, text
    finally:
        _shutdown(context_tc, generation_tc, context, generation)


# ---- (7) aligned or refused, at first contact, on the generation side ----


def test_servers_with_another_n_are_refused_at_first_contact_with_the_reason(errors):
    _, context = _server()
    context_tc = generation_tc = generation = None
    try:
        context_tc = _transceiver(context)
        _, generation = _server(method={"algorithm": "first_last_n", "first_n": 128, "last_n": LAST_N})
        generation_tc = _transceiver(generation)
        assert generation_tc._levels.method_params["first_n"] == 128
        endpoint = get_ctx_info_endpoint(context_tc)
        for request_id in (2, 3):  # the second request to that peer fails fast, with the same reason
            unique_rid = uuid.uuid4().int & 0x7FFFFFFFFFFFFFFF
            target = _generation_request(
                request_id, list(range(3000 * request_id, 3000 * request_id + 100)), unique_rid, 1, endpoint
            )
            assert generation.prepare_disagg_gen_init(target)
            target.context_current_position = target.prompt_len
            target.add_new_token(target.prompt_len, 0)
            del errors[:]
            generation_tc.request_and_receive_async(target)
            assert _settle(None, generation_tc, target) == LlmRequestState.DISAGG_TRANS_ERROR
            text = "\n".join(errors)
            assert (
                "cache levels are not aligned: parameter 'first_n' of the level method 'first_last_n' is 128 "
                "here and 64 on the peer."
            ) in text, text
            assert f"context peer at '{endpoint}' is incompatible" in text
            generation.free_resources(target)
    finally:
        _shutdown(context_tc, generation_tc, context, generation)


# ---- (2) from the snapshot until the hand-over ends the method moves nothing of the request ----


def test_the_requests_own_last_pass_moves_nothing_after_the_snapshot():
    """The executor delivers the step end of the last chunk AFTER the transfer was started (the
    non-overlap loop): the blocks that step would lower stay where the snapshot saw them."""
    method, manager = _server()
    try:
        pages = _Pages(manager, 4)
        api = ManagerLevelApi(manager)

        def last_chunk_then_step(request, snapshot):
            for chunk in CHUNKS[:-1]:
                _prefill_pass(manager, method, request, chunk, write=pages.write_new_blocks)
            _prefill_chunk(manager, request, CHUNKS[-1])
            batch = _context_batch([request])
            method.prepare_resources(batch)
            pages.write_new_blocks(request.py_request_id)
            request.move_to_next_context_chunk()
            manager.update_context_resources(batch)
            before = _block_levels(manager, request)
            assert [block for block in range(13) if before[block] == 1] == list(range(2, 8))
            if snapshot:
                lv.begin_handover(manager, request.py_request_id)
            method.update_resources(batch)
            torch.cuda.synchronize()
            return before, _block_levels(manager, request)

        # Without a hand-over the last pass lowers blocks 8 and 9.
        free = _request(1, list(range(1000, 1000 + PROMPT_TOKENS)))
        before, after = last_chunk_then_step(free, snapshot=False)
        assert [block for block in range(13) if after[block] == 1] == LOW and after != before
        # With the snapshot taken first, nothing moves; asked directly, every block answers NOT_ALLOWED.
        held = _request(2, list(range(4000, 4000 + PROMPT_TOKENS)))
        before, after = last_chunk_then_step(held, snapshot=True)
        assert after == before
        assert api.is_running(free) and not api.is_running(held)
        assert api.transfer({held: [8, 9], free: [8, 9]}, GPU_LO) == {
            2: [TransferResult.NOT_ALLOWED] * 2,
            1: [TransferResult.ALREADY_THERE] * 2,
        }
        assert _block_levels(manager, held) == before
        pages.check([1, 2], 13)
        # The hold ends with the request.
        manager.free_resources(held)
        assert not manager._level_mix_handover
        manager.free_resources(free)
    finally:
        _shutdown(manager)


def test_a_move_another_request_asks_for_a_shared_page_leaves_the_request_in_hand_over_alone():
    """Two requests have the same prefix; the first is being handed over. The second asks for blocks 18 to
    21 (without the hold its transfer moves all four, also 18 and 19, which the first has in its kept
    tail): the two shared blocks stay in level 0, where the first's source table names them."""
    method, manager = _server(max_batch_size=4)
    try:
        pages = _Pages(manager, 5)
        api = ManagerLevelApi(manager)
        group = pages.group
        prompt = list(range(1000, 1000 + 20 * BLOCK))
        first = _request(1, prompt, max_new_tokens=128)
        _prefill_pass(manager, method, first, len(prompt), write=pages.write_new_blocks)
        assert [block for block in range(20) if _block_levels(manager, first)[block] == 1] == list(range(2, 18))
        lv.begin_handover(manager, 1)  # the snapshot of the first request
        base = list(manager.kv_cache_map[1].get_base_page_indices(group))[:20]
        assert base[18] >= 0 and base[19] >= 0

        second = _request(2, prompt + list(range(7000, 7000 + 4 * BLOCK)), max_new_tokens=128)
        _prefill_pass(
            manager, method, second, second.prompt_len, write=lambda rid: pages.write_new_blocks(rid, share_from=1)
        )
        # The second's own blocks moved; the two it shares with the request in hand-over did not.
        assert _block_levels(manager, second)[16:24] == [1, 1, 0, 0, 1, 1, 0, 0]
        assert _block_levels(manager, first)[16:20] == [1, 1, 0, 0]
        assert list(manager.kv_cache_map[1].get_base_page_indices(group))[:20] == base
        assert api.transfer({second: [18, 19]}, GPU_LO) == {2: [TransferResult.BUSY] * 2}
        pages.check([1, 2], 24)
        # The hand-over ends with the first request: the blocks then move for the second.
        manager.free_resources(first)
        assert not manager._level_mix_handover
        assert api.transfer({second: [18, 19]}, GPU_LO) == {2: [TransferResult.MOVED] * 2}
        manager.free_resources(second)
    finally:
        _shutdown(manager)


# ---- (8) the generation server's admission of an incoming request ----


def _level_list(blocks, low):
    level = np.zeros(blocks, dtype=np.int8)
    level[low] = 1
    return level


def test_admission_of_an_incoming_request_on_the_generation_server():
    _, manager = _server(_kv({"gpu_lo_fraction": 0.02}))
    try:
        scheduler = _scheduler(manager, max_batch_size=2, max_num_tokens=8192)
        api = ManagerLevelApi(manager)
        group = api.default_layer_group()
        levels = {info.name: info for info in api.levels()}
        lo_slots = levels["gpu.lo"].pool_groups[
            manager.impl.get_life_cycle_pool_group_indices(CacheLevel(1))[group]
        ].slots
        limit = manager.level_mix_request_limit()
        blocks = 40
        assert blocks * BLOCK + 1 <= limit and lo_slots > 18, (limit, lo_slots)

        def incoming(request_id, tokens, level_list=None):
            blob = None if level_list is None else lv.encode_level_list({0: {group: level_list}})
            return _generation_request(request_id, tokens, 900 + request_id, 1, "tcp://127.0.0.1:1", blob)

        def refused(request):
            assert scheduler._try_schedule_disagg_gen_init(request, None) == (ScheduleAction.SKIP, 0)
            ((who, message),) = scheduler.take_lost_kv_requests()
            assert who is request and request.py_request_id not in manager.kv_cache_map
            return message

        prompt = list(range(100, 100 + blocks * BLOCK))
        # 1. A request that can never fit level 0 by itself is refused, as on the two normal paths.
        message = refused(incoming(1, list(range(100, 100 + limit))))
        assert "must fit GPU cache level 0 (gpu.hi) by itself" in message
        # 2. A low part that can never fit gpu.lo is refused with a sentence (with a gpu.lo of five slots:
        # tests/unittest/disaggregated/test_level_kv_transfer.py). This manager's gpu.lo holds the longest
        # request whatever its share (lo_slots), so a request that fits level 0 is never refused for it.
        low = list(range(2, blocks - 2))
        assert lo_slots >= blocks
        assert lv.incoming_refusal(manager, incoming(2, prompt, _level_list(blocks, low))) is None
        # 3. A list that is not of this prompt: the servers are not aligned.
        message = refused(incoming(3, prompt, _level_list(blocks - 3, [2, 3])))
        assert f"has {blocks - 3} blocks for layer group {group} and the prompt has {blocks} blocks" in message
        # 4. A list this server cannot read (another rank layout).
        request = incoming(4, prompt)
        request.py_disaggregated_params.opaque_state = lv.encode_level_list({3: {group: _level_list(blocks, [])}})
        assert "names the ranks [3] and this is rank 0" in refused(request)
        # 5. No list, and a list without a low block: every page in level 0, admitted as on main.
        for request_id, level_list in ((5, None), (6, _level_list(blocks, []))):
            request = incoming(request_id, prompt[: 20 * BLOCK], None if level_list is None else level_list[:20])
            assert scheduler._try_schedule_disagg_gen_init(request, None) == (ScheduleAction.SCHEDULED, 0)
            assert scheduler.take_lost_kv_requests() == []
            assert _block_levels(manager, request)[:20] == [0] * 20
            assert list(manager.kv_cache_map[request_id].get_in_place_page_indices(group))[:20] == [-1] * 20
            manager.free_resources(request)
        # 6. A request longer than the page table of one request is not allocated (the guard behind 1).
        too_long = incoming(7, list(range(100, 100 + (manager.max_blocks_per_seq + 1) * BLOCK)))
        assert manager.prepare_disagg_gen_init(too_long) is False
        manager.free_resources(too_long)
        # 7. A low part that fits gpu.lo: the native call reserves the pages there.
        low = list(range(2, 2 + lo_slots - 1))
        request = incoming(8, prompt[: 20 * BLOCK], _level_list(20, [block for block in low if block < 18]))
        named = [block for block in low if block < 18]
        assert lv.incoming_in_place_blocks(manager, request, 0)[group] == named
        if not _has_resize_incoming():
            pytest.skip("waits for the native call that reserves an incoming page in gpu.lo (resize_incoming)")
        assert scheduler._try_schedule_disagg_gen_init(request, None) == (ScheduleAction.SCHEDULED, 0)
        in_place = list(manager.kv_cache_map[8].get_in_place_page_indices(group))[:20]
        assert [block for block in range(20) if in_place[block] >= 0] == named
        manager.free_resources(request)
    finally:
        _shutdown(manager)


def _has_resize_incoming() -> bool:
    """Whether the build has the native call that reserves an incoming page in gpu.lo."""
    from tensorrt_llm.runtime import kv_cache_manager_v2 as native

    return hasattr(native._KVCache, "resize_incoming")


# ---- (9) start-up: pipelined transfer and generation-first scheduling ----


def test_pipelined_transfer_and_generation_first_are_refused_with_a_level_method():
    _, manager = _server()
    transceiver = None
    try:
        with pytest.raises(ValueError) as error:
            _transceiver(manager, enable_pipelined_transfer=True)
        assert (
            "enable_pipelined_transfer is not supported with a level method that keeps blocks in a "
            "low-precision GPU level ('first_last_n'"
        ) in str(error.value)
        transceiver = _transceiver(manager)
        tokens = list(range(100))
        request = _context_request(1, tokens, 77)
        assert transceiver.level_method_refusal(request) is None  # the default order
        request.py_disaggregated_params.schedule_style = DisaggScheduleStyle.CONTEXT_FIRST
        assert transceiver.level_method_refusal(request) is None
        request.py_disaggregated_params.schedule_style = DisaggScheduleStyle.GENERATION_FIRST
        assert transceiver.level_method_refusal(request).startswith(
            "The level method 'first_last_n' keeps blocks in a low-precision GPU level, and disaggregated "
            "serving then needs schedule_style 'context_first' (the default)"
        )
    finally:
        _shutdown(transceiver, manager)

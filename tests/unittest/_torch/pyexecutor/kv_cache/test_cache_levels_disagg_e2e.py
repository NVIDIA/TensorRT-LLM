# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Disaggregated serving with a low-precision GPU level (gpu.lo), end to end without a model.

A context server and a generation server in one process, each a real manager built by the level method first
N / last N (``DSACacheManagerV2`` = GLM-5.2's class, ``DeepseekV4CacheManager`` = DeepSeek-V4's) with a real
``KvCacheTransceiverV2`` over NIXL. The requests go through the product's own calls: the snapshot and the level
list on the context server (``respond_and_send_async``), the allocation by that list on the generation server
(``prepare_disagg_gen_init``), the receive, the commit.

- aligned servers: every block arrives in the level it has on the context server, with its bytes;
- a level without room: the request waits as it does on main;
- a peer that is not aligned: refused at first contact.
"""

import os
import time
import uuid

import cache_levels_compat_helpers as C
import numpy as np
import pytest
import torch
from cache_levels_helpers import (
    BLOCK,
    METHOD,
    Bytes,
    _built,
    _context_batch,
    _dsv4_builder,
    _from_mains_factory,
    _low_blocks,
    _prefill_chunk,
    _prefill_pass,
    _random_fp8,
    _scheduler,
    build_with_method,
    clean_level_state,  # noqa: F401  (autouse)
    needs_gpu,
    run_request,
)
from cache_levels_helpers import _free as _free_request
from cache_levels_helpers import _method_kv as _kv

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.disaggregation.base import CacheKind
from tensorrt_llm._torch.disaggregation.resource import levels as lv
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods.layout import FirstLastNLevelConfig
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.transfer import encode_level_list
from tensorrt_llm._torch.pyexecutor.llm_request import (
    LlmRequest,
    LlmRequestState,
    LlmRequestType,
    SamplingConfig,
)
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import ScheduleAction
from tensorrt_llm._utils import is_sm_100f
from tensorrt_llm.bindings.executor import FinishReason
from tensorrt_llm.disaggregated_params import DisaggregatedParams
from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(),
    reason="a CUDA GPU of the SM100 family is required",
)

COMPLETE = LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
FAILED = LlmRequestState.DISAGG_TRANS_ERROR


@pytest.fixture
def errors(monkeypatch):
    """The lines the package's logger was asked to write as errors and warnings."""
    from tensorrt_llm.logger import logger

    lines = []
    monkeypatch.setattr(logger, "error", lambda message, *_, **__: lines.append(str(message)))
    monkeypatch.setattr(logger, "warning", lambda message, *_, **__: lines.append(str(message)))
    return lines


@pytest.fixture(autouse=True)
def single_host_transport(monkeypatch):
    """Two transfer agents in one process on one GPU: UCX without cuda_ipc, on the loopback device."""
    for name, value in (
        ("UCX_TLS", "^cuda_ipc,ib,gdr_copy"),
        ("UCX_NET_DEVICES", "lo"),
        ("UCX_MM_ERROR_HANDLING", "y"),
        ("TRTLLM_NIXL_NUM_THREADS", "1"),
    ):
        if name not in os.environ:
            monkeypatch.setenv(name, value)


def _bound(built):
    _, method, manager = built
    method.bind_kv_cache_managers(manager)
    return method, manager


class _Dsa:
    """``DSACacheManagerV2``: 32 tokens per block, N = 64."""

    name, block, method = "dsa", BLOCK, METHOD

    def server(self, block_reuse=True, cache_levels=None):
        return _bound(_built(_kv(cache_levels, enable_block_reuse=block_reuse), dict(self.method)))


class _Dsv4:
    """``DeepseekV4CacheManager``: 128 tokens per block, N = 128; of its three layer groups only the
    compressed full history is held in gpu.lo (the two sliding-window groups stay in level 0)."""

    name, block = "dsv4", 128
    method = {"algorithm": "first_last_n", "first_n": 128, "last_n": 128}

    def server(self, block_reuse=True, cache_levels=None):
        kv = _kv(
            cache_levels, max_tokens=8192, event_buffer_max_size=0, enable_block_reuse=block_reuse
        )
        return _bound(_built(kv, dict(self.method), builder=_dsv4_builder))


FAMILIES = {"dsa": _Dsa(), "dsv4": _Dsv4()}

# The first prompt, its chunks, the blocks in gpu.lo when the method's step end ran after every chunk
# ("low") or when the last one comes after the snapshot ("low_held"), the tokens and chunks of turn 2.
SHAPES = {
    "dsa": dict(
        tokens=12 * 32 + 16,
        chunks=(160, 160, 80),
        low=list(range(2, 10)),
        low_held=list(range(2, 8)),
        more=10 * 32 + 26,
        more_chunks=(160, 186),
    ),
    "dsv4": dict(
        tokens=4 * 128 + 88,
        chunks=(256, 256, 88),
        low=[1, 2],
        low_held=[1, 2],
        more=400,
        more_chunks=(200, 200),
    ),
}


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


def _transceiver(manager):
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

    return KvCacheTransceiverV2(
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1, enable_attention_dp=False),
        dist=_OneRank(),
        kv_cache_manager=manager,
        cache_transceiver_config=CacheTransceiverConfig(
            backend="NIXL", transceiver_runtime="PYTHON", max_tokens_in_buffer=512
        ),
    )


def _shutdown(*objects):
    for item in objects:
        if item is not None:
            try:
                item.shutdown()
            except Exception as error:  # a failed shutdown must not hide the test's own failure
                print(f"shutdown of {type(item).__name__} failed: {error}")


def _unique():
    return uuid.uuid4().int & 0x7FFFFFFFFFFFFFFF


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


def _context_request(request_id, tokens):
    kind = LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY
    return _disagg_request(
        request_id, tokens, kind, request_type="context_only", disagg_request_id=_unique()
    )


def _generation_request(request_id, tokens, source_id, endpoint, level_list=None, unique_rid=None):
    return _disagg_request(
        request_id,
        tokens,
        LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY,
        request_type="generation_only",
        ctx_request_id=source_id,
        ctx_dp_rank=0,
        ctx_info_endpoint=endpoint,
        disagg_request_id=_unique() if unique_rid is None else unique_rid,
        opaque_state=level_list,
    )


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


def _span(address, nbytes):
    return torch.as_tensor(_Raw(address, nbytes), device="cuda")


def _paged_groups(page_table):
    return [g for g, group in enumerate(page_table.layer_groups) if group.kind == CacheKind.PAGED]


def _pools_of(page_table, group):
    return page_table.pool_groups[page_table.layer_groups[group].pool_group_idx].pools


class _RawPages:
    """Gives every new level-0 page of a request random bytes (FP8 codes without the two NaN codes, which the
    record codecs keep), as the model's forward would write them; a reused block keeps what it holds."""

    def __init__(self, manager, transceiver, seed):
        self.manager, self.table = manager, transceiver._page_table
        self.generator = torch.Generator().manual_seed(seed)
        self.filled = {}  # request id -> {(layer group, block)}

    def write_new_blocks(self, request_id):
        cache = self.manager.kv_cache_map[request_id]
        reused = int(cache.num_committed_tokens) // int(self.table.tokens_per_block)
        groups = _paged_groups(self.table)
        filled = self.filled.setdefault(request_id, {(g, b) for g in groups for b in range(reused)})
        for group in groups:
            for block, slot in enumerate(cache.get_base_page_indices(group)):
                if slot >= 0 and (group, block) not in filled:
                    for pool in _pools_of(self.table, group):
                        address = pool.base_address + int(slot) * pool.slot_stride_bytes
                        _span(address, pool.slot_bytes).copy_(
                            _random_fp8((int(pool.slot_bytes),), self.generator)
                        )
                    filled.add((group, block))
        torch.cuda.synchronize()


def _locate(transceiver, chunk, address):
    """(level, layer group, block) of the page of ``chunk`` that holds ``address``."""
    for low in transceiver._low_pools or ():
        base, stride = low.pool.base_address, low.pool.slot_stride_bytes
        if base <= address < base + low.pool.num_slots * stride:
            slot, offset = divmod(address - base, stride)
            assert offset == 0, "a page of gpu.lo is written whole"
            table = chunk.low_block_ids_per_layer_groups[low.layer_group_id]
            (block,) = np.flatnonzero(table == slot)
            return "lo", low.layer_group_id, int(block)
    table = transceiver._page_table
    for group in _paged_groups(table):
        for pool in _pools_of(table, group):
            stride = pool.slot_stride_bytes
            if pool.base_address <= address < pool.base_address + pool.num_slots * stride:
                slot = (address - pool.base_address) // stride
                blocks = np.flatnonzero(chunk.block_ids_per_layer_groups[group] == slot)
                if blocks.size:
                    return "hi", group, int(blocks[0])
    raise AssertionError(f"address {address:#x} is in no page the request names")


def _expected_pages(source, destination):
    """What must travel by the two pairs of tables: {(layer group, block): level}."""
    pages = {}
    tables = {
        "hi": (source.block_ids_per_layer_groups, destination.block_ids_per_layer_groups),
        "lo": (source.low_block_ids_per_layer_groups, destination.low_block_ids_per_layer_groups),
    }
    for group, kind in enumerate(source.kind_per_layer_group):
        if kind != CacheKind.PAGED:
            continue
        for name, (src, dst) in tables.items():
            for block in np.flatnonzero((src[group] >= 0) & (dst[group] >= 0)):
                assert (group, int(block)) not in pages
                pages[group, int(block)] = name
    return pages


def _page_levels(manager, request_id, blocks):
    """The level of every block's page, per layer group (-1 = no page), as the manager reports it."""
    cache = manager.kv_cache_map[request_id]
    groups = len(manager.impl.get_life_cycle_pool_group_indices(CacheLevel(0)))
    return {g: cache.get_page_info(g)["level"][:blocks].tolist() for g in range(groups)}


def _lows(levels):
    return [block for block, level in enumerate(levels) if level == 1]


def _free(manager, level):
    return [int(s.free) for s in manager.impl.get_storage_statistics(CacheLevel(level))]


def _moves(manager):
    """Every page the native manager moved between cache levels, by (source, destination, group, cause)."""
    return sorted(manager.impl.get_level_counters()["moved"])


class _Pair:
    """A context server and a generation server of one family; every write the context server builds is
    kept in ``writes``."""

    def __init__(self, monkeypatch, family, generation=None):
        self.family = family
        self.context_tc = self.generation_tc = self.generation = None
        self.context_method, self.context = family.server()
        try:
            self.context_tc = _transceiver(self.context)
            self.generation_method, self.generation = family.server(**(generation or {}))
            self.generation_tc = _transceiver(self.generation)
        except BaseException:
            self.close()
            raise
        self.endpoint = self.context_tc.get_disaggregated_params()["ctx_info_endpoint"][0]
        self.pages = _RawPages(self.context, self.context_tc, 31)
        self.group = self.context_tc._low_pools[0].layer_group_id
        self.writes = []
        sender = self.context_tc._transfer_worker._sender
        build = sender._build_kv_write_meta

        def record(task, info):
            self.writes.append(build(task, info))
            return self.writes[-1]

        monkeypatch.setattr(sender, "_build_kv_write_meta", record)

    def close(self):
        _shutdown(self.context_tc, self.generation_tc, self.context, self.generation)

    def prefill(self, request, chunks, step_end_after_snapshot=False):
        """The context server: the chunks with the method's step end after each, then the snapshot
        (``respond_and_send_async``); ``step_end_after_snapshot``: the executor's non-overlap loop, whose
        last step end comes after the snapshot. Returns the source tables."""
        write = self.pages.write_new_blocks
        for chunk in chunks[:-1]:
            _prefill_pass(self.context, self.context_method, request, chunk, write=write)
        _prefill_chunk(self.context, request, chunks[-1])
        batch = _context_batch([request])
        self.context_method.prepare_resources(batch)
        write(request.py_request_id)
        request.move_to_next_context_chunk()
        self.context.update_context_resources(batch)
        if not step_end_after_snapshot:
            self.context_method.update_resources(batch)
        request.add_new_token(7, 0)  # the first generated token
        self.context_tc.respond_and_send_async(request)
        if step_end_after_snapshot:
            self.context_method.update_resources(batch)
        torch.cuda.synchronize()
        assert request.state == LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS
        return self.context_tc._describe_local(request)

    def answer(self, source, request_id, tokens):
        """The generation request the proxy builds from the context server's answer."""
        params = source.py_disaggregated_params
        return _generation_request(
            request_id,
            tokens,
            source.py_request_id,
            self.endpoint,
            source.py_kv_level_list,
            params.disagg_request_id,
        )

    def receive(self, target, admitted=False, seconds=120):
        """The generation server: admission, the receive and the wait; (destination tables, state)."""
        if not admitted:
            assert self.generation.prepare_disagg_gen_init(target)
        target.context_current_position = target.prompt_len
        target.add_new_token(target.prompt_len, 0)
        destination = self.generation_tc._describe_local(target)
        self.generation_tc.request_and_receive_async(target)
        deadline = time.monotonic() + seconds
        while target.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS:
            assert time.monotonic() < deadline, "the transfer did not end"
            self.context_tc.check_context_transfer_status(0, mark_complete=True)
            self.generation_tc.check_gen_transfer_status(0)
            time.sleep(0.02)
        torch.cuda.synchronize()
        return destination, target.state

    def travelled(self, meta, source, destination):
        """What one write carried, {(layer group, block): level}: every fragment holds the same bytes at
        both ends and is the same block in the same level on both servers."""
        pages = {}
        fragments = meta.src_ptrs.tolist(), meta.dst_ptrs.tolist(), meta.sizes.tolist()
        for src, dst, size in zip(*fragments):
            here = _locate(self.context_tc, source, src)
            assert here == _locate(self.generation_tc, destination, dst)
            assert torch.equal(_span(src, size), _span(dst, size)), here
            assert pages.setdefault(here[1:], here[0]) == here[0]
        return pages


@pytest.mark.parametrize("family", ["dsa", "dsv4"])
@pytest.mark.parametrize("step_end_after_snapshot", [False, True], ids=["overlap", "non-overlap"])
def test_aligned_servers_hand_each_block_over_into_its_level(
    monkeypatch, errors, family, step_end_after_snapshot
):
    """Turn 1: a prompt of three chunks, its blocks in both levels at the snapshot. Turn 2: the conversation
    goes on; the generation server holds turn 1 and receives only the rest. Each block arrives in the level it
    has on the context server with its bytes, nothing moves on either server for it, and the context server
    moves nothing of the request until the hand-over has ended."""
    shape, kind = SHAPES[family], FAMILIES[family]
    pair = _Pair(monkeypatch, kind)
    try:
        group, context, generation = pair.group, pair.context, pair.generation
        first = list(range(1000, 1000 + shape["tokens"]))
        blocks = -(-len(first) // kind.block)
        source = _context_request(1, first)
        tables = pair.prefill(source, shape["chunks"], step_end_after_snapshot)
        expected_low = shape["low_held" if step_end_after_snapshot else "low"]
        context_levels = _page_levels(context, 1, blocks)
        assert _lows(context_levels[group]) == expected_low
        assert all(not _lows(levels) for g, levels in context_levels.items() if g != group)
        moves = _moves(context), _moves(generation)

        target = pair.answer(source, 2, first)
        destination, state = pair.receive(target)
        assert state == COMPLETE and target.py_kv_transfer_verified is True, errors
        (meta,) = pair.writes
        pages = pair.travelled(meta, tables, destination)
        assert pages == _expected_pages(tables, destination)
        assert sorted(b for (g, b), level in pages.items() if level == "lo") == expected_low
        assert sorted(b for (g, b), level in pages.items() if g == group) == list(range(blocks))
        assert _page_levels(generation, 2, blocks) == context_levels
        assert (_moves(context), _moves(generation)) == moves
        pair.generation_tc.commit_blocks_for_reuse(target)
        committed = generation.kv_cache_map[2].get_page_info(group)["committed"]
        assert committed[: len(first) // kind.block].all()
        assert source.state == LlmRequestState.DISAGG_CONTEXT_COMPLETE
        assert not context._cache_levels_handover  # the hold ended with the last written byte
        context.free_resources(source)
        generation.free_resources(target)

        # Turn 2: only the blocks the generation server does not have travel, each into its level.
        del pair.writes[:]
        second = first + list(range(7000, 7000 + shape["more"]))
        blocks = -(-len(second) // kind.block)
        source = _context_request(3, second)
        tables = pair.prefill(source, shape["more_chunks"])
        context_levels = _page_levels(context, 3, blocks)
        target = pair.answer(source, 4, second)
        assert generation.prepare_disagg_gen_init(target)
        have = int(generation.kv_cache_map[4].num_committed_tokens) // kind.block
        assert have == len(first) // kind.block
        moves = _moves(generation)
        destination, state = pair.receive(target, admitted=True)
        assert state == COMPLETE and target.py_kv_transfer_verified is True, errors
        (meta,) = pair.writes
        pages = pair.travelled(meta, tables, destination)
        assert pages == _expected_pages(tables, destination)
        assert sorted(b for (g, b) in pages if g == group) == list(range(have, blocks))
        assert all((name == "lo") == (context_levels[g][b] == 1) for (g, b), name in pages.items())
        generation_levels = _page_levels(generation, 4, blocks)
        assert generation_levels[group][have:] == context_levels[group][have:]
        assert _lows(generation_levels[group][:have]) == [b for b in expected_low if b < have]
        assert _moves(generation) == moves
        context.free_resources(source)
        generation.free_resources(target)
    finally:
        pair.close()


def test_no_room_in_gpu_lo_is_mains_no_room():
    """Two incoming requests whose gpu.lo blocks do not both fit: the second is neither admitted nor refused,
    nothing of either level changed for it, and the scheduler admits it once the first has ended."""
    _, manager = FAMILIES["dsa"].server(cache_levels={"gpu_lo_fraction": 0.02})
    try:
        scheduler = _scheduler(manager, max_batch_size=4, max_num_tokens=8192)
        (low,) = lv.describe_low_pools(manager)
        count = low.pool.num_slots // 2 + 1  # two requests' low blocks do not fit
        blocks = count + 4  # the first two and the last two blocks arrive in level 0

        def incoming(request_id):
            tokens = list(range(10000 * request_id, 10000 * request_id + blocks * BLOCK))
            level_list = encode_level_list({0: {low.layer_group_id: [2, 2 + count]}})
            return _generation_request(request_id, tokens, request_id, "tcp://unused:1", level_list)

        first, second = incoming(1), incoming(2)
        assert scheduler._try_schedule_disagg_gen_init(first, None) == (ScheduleAction.SCHEDULED, 0)
        before = _free(manager, 0), _free(manager, 1), _moves(manager)
        assert scheduler._try_schedule_disagg_gen_init(second, None) == (ScheduleAction.SKIP, 0)
        assert scheduler.take_lost_kv_requests() == []
        assert (_free(manager, 0), _free(manager, 1), _moves(manager)) == before
        manager.free_resources(first)
        assert scheduler._try_schedule_disagg_gen_init(second, None)[0] == ScheduleAction.SCHEDULED
        levels = _page_levels(manager, 2, blocks)[low.layer_group_id]
        assert _lows(levels) == list(range(2, 2 + count))
        manager.free_resources(second)
    finally:
        _shutdown(manager)


def test_a_peer_that_is_not_aligned_is_refused_at_first_contact(monkeypatch, errors):
    """The generation server has no gpu.lo (block reuse off), the context server has one: every request of
    the generation server to that peer fails at first contact, with the sentence that names the difference."""
    pair = _Pair(monkeypatch, FAMILIES["dsa"], generation={"block_reuse": False})
    try:
        assert pair.generation_tc._low_pools is None
        for request_id in (2, 3):
            tokens = list(range(1000 * request_id, 1000 * request_id + 100))
            target = _generation_request(request_id, tokens, 1, pair.endpoint)
            del errors[:]
            assert pair.receive(target)[1] == FAILED
            text = "\n".join(errors)
            assert (
                "cache levels are not aligned: this server has no low-precision GPU level (gpu.lo), the peer "
                f"has gpu.lo (layer group {pair.group} in "
            ) in text, text
            assert f"context peer at '{pair.endpoint}' is incompatible" in text
            pair.generation.free_resources(target)
        assert pair.writes == []
    finally:
        pair.close()


@needs_gpu
def test_a_request_in_hand_over_gets_no_last_step():
    """Disaggregated serving: from the snapshot of a hand-over until the request ends, its blocks stay in the
    level the snapshot saw them in (``KVCacheManagerV2.hold_block_levels``; the level API then
    says the request is not running). So it gets no last step, also when it finishes normally: nothing of it
    is lowered, where the same request without a hand-over has its blocks outside the first / last N lowered."""
    manager = build_with_method(
        "glm52", _from_mains_factory(FirstLastNLevelConfig(first_n=64, last_n=64))
    )
    try:
        method = C.method_of(manager)
        pages = Bytes(manager, "glm52", 20261274)
        group = pages.dsa.group
        free = C.request(1, C.prompt("glm52", 12, seed=1000), max_new_tokens=1)
        assert _low_blocks(run_request(manager, free, 0, pages), manager)[group] == list(
            range(2, 10)
        )
        assert method.last_steps == 1
        # The same pass for a request whose hand-over starts after the manager's update of the pass.
        held = C.request(2, C.prompt("glm52", 12, seed=50000), max_new_tokens=1)
        C.prefill(manager, held)
        batch = C.context_batch([held])
        pages.fill(2)
        held.move_to_next_context_chunk()
        C.start_generation(held)
        held.py_decoding_iter = 1
        held.finish_by(FinishReason.LENGTH, 0)
        manager.update_context_resources(batch)
        manager.hold_block_levels(2)
        assert not method.kv.is_running(held)
        where = _free_request(manager, held, pages)
        method.update_resources(batch)
        assert _low_blocks(where, manager)[group] == [] and set(where["levels"][group]) == {
            "gpu.hi"
        }
        assert method.last_steps == 1
        assert not manager._cache_levels_handover  # the hold ended with the request
    finally:
        manager.shutdown()

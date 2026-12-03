# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Disaggregated serving with cache levels, end to end without a model.

A context server and a generation server, each a real manager built by the level method first N / last N (a
low-precision GPU level, gpu.lo, read in place) with a real ``KvCacheTransceiverV2`` over NIXL: in ONE process
(both target classes: ``DSACacheManagerV2`` = GLM-5.2's, ``DeepseekV4CacheManager`` = DeepSeek-V4's) and in TWO
processes on one GPU. The requests go through the product's own calls on both sides: the snapshot and the
answer's level list on the context server (``respond_and_send_async``), the allocation by that list on the
generation server (``prepare_disagg_gen_init``), the receive, the commit.

What is checked after a hand-over: every block that travelled is in the SAME level on both servers and holds
the SAME bytes (every fragment the context server wrote is read back at both ends; a page of gpu.lo goes to
gpu.lo, a page of level 0 to level 0, in every layer group, DeepSeek-V4's sliding-window groups included);
nothing was encoded or decoded for the hand-over; the generation server's own method then treats the blocks
as its own.

- a prompt of several chunks (blocks in both levels at the snapshot) and a prompt of one chunk (every block
  still in level 0 at the snapshot);
- a second turn: the generation server already holds a prefix, part of it in gpu.lo: only the missing blocks
  travel, also when the prefix ends inside a block that is in gpu.lo;
- the receiving request is suspended and resumed before the data arrives;
- a failed transfer releases the reserved pages and commits nothing;
- the context server's pages are released when the hand-over ends;
- two servers that are not aligned (another N, block reuse off on one side, a level method on one side only)
  are refused with a sentence that names the difference.
"""

import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from collections import Counter

import numpy as np
import pytest
import torch
from test_level_method_interface import (  # noqa: F401  (clean_switch is an autouse fixture)
    METHOD,
    _built,
    _dsv4_builder,
    _generation_pass,
    _kv,
    _prefill_pass,
    clean_switch,
)
from test_level_mix_capacity import (
    BLOCK,
    _context_batch,
    _dsa_manager,
    _Pages,
    _prefill_chunk,
    _random_fp8,
    _request,
)
from test_level_mix_disagg import (  # noqa: F401  (errors, single_host_transport are fixtures)
    CHUNKS,
    HIGH,
    LOW,
    PROMPT_TOKENS,
    _block_levels,
    _context_request,
    _generation_request,
    _Raw,
    _settle,
    _shutdown,
    _transceiver,
    errors,
    get_ctx_info_endpoint,
    single_host_transport,
)

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.disaggregation.base import CacheKind
from tensorrt_llm._torch.disaggregation.resource import levels as lv
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_switch
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._utils import is_sm_100f
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(), reason="a CUDA GPU of the SM100 family is required"
)

IN_PROGRESS = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
COMPLETE = LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
FAILED = LlmRequestState.DISAGG_TRANS_ERROR
NOT_VERIFIED = (
    "with cache levels (a level method with a low-precision GPU level) a hand-over whose written bytes do "
    "not equal the bytes of the pages this server published fails the request"
)


def _unique():
    return uuid.uuid4().int & 0x7FFFFFFFFFFFFFFF


# ---- the two model families --------------------------------------------------------------------------------------


class _Dsa:
    """``DSACacheManagerV2`` (GLM-5.2's class): 32 tokens per block, N = 64."""

    name = "dsa"
    block = BLOCK
    method = METHOD

    def server(self, method="default", block_reuse=True, host_bytes=0):
        kv = _kv(enable_block_reuse=block_reuse, host_bytes=host_bytes)
        if method is None:
            level_mix_switch.apply_level_mix_config(None, reset=True)
            return None, _dsa_manager(kv_cache_config=kv)
        _, built, manager = _built(kv, dict(self.method if method == "default" else method))
        built.bind_kv_cache_managers(manager)
        return built, manager


class _Dsv4:
    """``DeepseekV4CacheManager`` (DeepSeek-V4's class): 128 tokens per block, N = 128; three layer groups,
    of which only the compressed full history is held in gpu.lo (two sliding-window groups stay in level 0)."""

    name = "dsv4"
    block = 128
    method = {"algorithm": "first_last_n", "first_n": 128, "last_n": 128}

    def server(self, method="default", block_reuse=True):
        kv = _kv(max_tokens=8192, event_buffer_max_size=0, enable_block_reuse=block_reuse)
        if method is None:
            level_mix_switch.apply_level_mix_config(None, reset=True)
            return None, _dsv4_builder(kv)
        _, built, manager = _built(kv, dict(self.method if method == "default" else method), builder=_dsv4_builder)
        built.bind_kv_cache_managers(manager)
        return built, manager


FAMILIES = {"dsa": _Dsa(), "dsv4": _Dsv4()}


# ---- raw pages -----------------------------------------------------------------------------------------------------


def _span(address, nbytes):
    """Device memory at an address, as a uint8 view."""
    return torch.as_tensor(_Raw(address, nbytes), device="cuda")


def _stride(pool):
    return int(pool.slot_stride_bytes or pool.slot_bytes)


def _paged_groups(page_table):
    return [group for group, layer_group in enumerate(page_table.layer_groups) if layer_group.kind == CacheKind.PAGED]


class _RawPages:
    """Gives every new level-0 page of a request (every layer group, every pool) random bytes: what the
    model's forward would write. FP8 codes without the two NaN codes, so that the record codecs keep them.
    A block the request reused from the prefix tree keeps what it holds."""

    def __init__(self, manager, transceiver, seed):
        self.manager = manager
        self.table = transceiver._page_table
        self.generator = torch.Generator().manual_seed(seed)
        self.filled = {}  # request id -> {(layer group, block)}

    def write_new_blocks(self, request_id, share_from=None):
        cache = self.manager.kv_cache_map[request_id]
        filled = self.filled.get(request_id)
        if filled is None:
            reused = int(cache.num_committed_tokens) // int(self.table.tokens_per_block)
            filled = self.filled[request_id] = {
                (group, block) for group in _paged_groups(self.table) for block in range(reused)
            }
        for group in _paged_groups(self.table):
            pools = self.table.pool_groups[self.table.layer_groups[group].pool_group_idx].pools
            for block, slot in enumerate(cache.get_base_page_indices(group)):
                if slot < 0 or (group, block) in filled:
                    continue
                for pool in pools:
                    page = _span(pool.base_address + int(slot) * _stride(pool), pool.slot_bytes)
                    page.copy_(_random_fp8((int(pool.slot_bytes),), self.generator))
                filled.add((group, block))
        torch.cuda.synchronize()


def _locate(transceiver, chunk, address):
    """(level, layer group, block) of the page of ``chunk`` that holds ``address``."""
    levels = transceiver._levels
    if levels is not None and chunk.low_block_ids_per_layer_groups is not None:
        for low in levels.low_pools:
            pool, stride = low.pool, _stride(low.pool)
            if pool.base_address <= address < pool.base_address + pool.num_slots * stride:
                slot, offset = divmod(address - pool.base_address, stride)
                assert offset == 0, "a page of gpu.lo is written whole"
                (block,) = np.flatnonzero(chunk.low_block_ids_per_layer_groups[low.layer_group_id] == slot)
                return "lo", low.layer_group_id, int(block)
    table = transceiver._page_table
    for group in _paged_groups(table):
        for pool in table.pool_groups[table.layer_groups[group].pool_group_idx].pools:
            stride = _stride(pool)
            if pool.base_address <= address < pool.base_address + pool.num_slots * stride:
                slot = (address - pool.base_address) // stride
                blocks = np.flatnonzero(chunk.block_ids_per_layer_groups[group] == slot)
                if blocks.size:
                    return "hi", group, int(blocks[0])
    raise AssertionError(f"address {address:#x} is in no page the request names")


def _expected_pages(source, destination):
    """What must travel by the two pairs of tables: {(layer group, block): level}. A block the two servers
    hold in different levels is in neither pair and is an error of the test's set-up."""
    pages = {}
    for group, kind in enumerate(source.kind_per_layer_group):
        if kind != CacheKind.PAGED:
            continue
        for name, src, dst in (
            ("hi", source.block_ids_per_layer_groups, destination.block_ids_per_layer_groups),
            ("lo", source.low_block_ids_per_layer_groups, destination.low_block_ids_per_layer_groups),
        ):
            if src is None or dst is None:
                continue
            for block in np.flatnonzero((np.asarray(src[group]) >= 0) & (np.asarray(dst[group]) >= 0)):
                assert (group, int(block)) not in pages
                pages[group, int(block)] = name
    return pages


def _page_levels(manager, request_id, blocks):
    """The level of every block's page, per layer group (-1 = no page), as the manager reports it."""
    cache = manager.kv_cache_map[request_id]
    groups = len(manager.impl.get_life_cycle_pool_group_indices(CacheLevel(0)))
    return {group: cache.get_page_info(group)["level"][:blocks].tolist() for group in range(groups)}


def _locked(manager, level):
    """Slots of a cache level that a request holds locked (neither free nor evictable), per pool group."""
    statistics = manager.impl.get_storage_statistics(CacheLevel(level))
    return [int(s.total) - int(s.free) - int(s.evictable) for s in statistics]


def _free(manager, level):
    return [int(s.free) for s in manager.impl.get_storage_statistics(CacheLevel(level))]


def _conversions(manager):
    """Pages encoded and decoded since the manager was built (every layer group), and the pages moved between
    the two GPU levels: the native manager's own counters. Plain copies are not conversions."""
    pages = manager.impl.migration_op_pages()
    converted = {name: int(pages[name]) for name in sorted(pages) if name != "RAW_COPY"}
    return converted, tuple(int(count) for count in manager.impl.device_level_moves())


# ---- a pair of servers in one process ------------------------------------------------------------------------------


class _Pair:
    """A context server and a generation server in this process."""

    def __init__(self, monkeypatch, family, seeds=(31, 32), generation=None, both=None):
        self.family = family
        self.context_tc = self.generation_tc = self.context = self.generation = None
        try:
            self.context_method, self.context = family.server(**(both or {}))
            self.context_tc = _transceiver(self.context)
            self.generation_method, self.generation = family.server(**dict(both or {}, **(generation or {})))
            self.generation_tc = _transceiver(self.generation)
        except BaseException:
            self.close()
            raise
        self.endpoint = get_ctx_info_endpoint(self.context_tc)
        self.context_pages = self._pages(self.context, self.context_tc, seeds[0])
        self.generation_pages = self._pages(self.generation, self.generation_tc, seeds[1])
        self.group = self.context_tc._levels.low_pools[0].layer_group_id
        self.writes = []  # every write the context server built
        self.edit_write = None  # a test's change of a write before it is sent (a failure it injects)
        sender = self.context_tc._transfer_worker._sender
        build = sender._build_kv_write_meta

        def record(task, info):
            meta = build(task, info)
            if self.edit_write is not None:
                meta = self.edit_write(meta)
            self.writes.append(meta)
            return meta

        monkeypatch.setattr(sender, "_build_kv_write_meta", record)

    def close(self):
        _shutdown(self.context_tc, self.generation_tc, self.context, self.generation)

    def _pages(self, manager, transceiver, seed):
        """Known rows for the DSA class (read back through the manager's own reader), raw bytes otherwise."""
        if self.family.name == "dsa":
            return _Pages(manager, seed)
        return _RawPages(manager, transceiver, seed)

    # the context server
    def prefill(self, request, chunks, share_from=None, step_end_after_snapshot=False):
        """Prefill ``request`` in chunks with the method's step end after every chunk, then the snapshot
        (``respond_and_send_async``). ``step_end_after_snapshot``: the executor's non-overlap loop, which
        starts the hand-over before the method's step end of the last pass. Returns the source tables."""

        def write(request_id):
            self.context_pages.write_new_blocks(request_id, share_from=share_from)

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
            torch.cuda.synchronize()
        request.add_new_token(7, 0)  # the first generated token
        self.context_tc.respond_and_send_async(request)
        if step_end_after_snapshot:
            self.context_method.update_resources(batch)
            torch.cuda.synchronize()
        assert request.state == LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS
        return self.context_tc._describe_local(request)

    def answer(self, source, request_id, tokens, unique_rid):
        """The generation request the proxy builds from the context server's answer."""
        return _generation_request(
            request_id, tokens, unique_rid, source.py_request_id, self.endpoint, source.py_kv_level_list
        )

    # the generation server
    def receive(self, target, admitted=False):
        """Admission, the receive and the wait; returns (destination tables, final state)."""
        if not admitted:
            assert self.generation.prepare_disagg_gen_init(target)
        target.context_current_position = target.prompt_len
        target.add_new_token(target.prompt_len, 0)
        destination = self.generation_tc._describe_local(target)
        self.generation_tc.request_and_receive_async(target)
        state = _settle(self.context_tc, self.generation_tc, target)
        torch.cuda.synchronize()
        return destination, state

    def travelled(self, meta, source, destination):
        """What one write carried: {(layer group, block): level} and the bytes per level. Every fragment
        holds the same bytes at both ends and joins the same block in the same level on both servers."""
        pages, nbytes = {}, Counter()
        for src, dst, size in zip(meta.src_ptrs.tolist(), meta.dst_ptrs.tolist(), meta.sizes.tolist()):
            here = _locate(self.context_tc, source, src)
            there = _locate(self.generation_tc, destination, dst)
            assert here == there, (here, there)
            assert torch.equal(_span(src, size), _span(dst, size)), here
            assert pages.setdefault(here[1:], here[0]) == here[0]
            nbytes[here[0]] += size
        return pages, nbytes


def _begin_generation(request):
    """The request leaves the hand-over: it generates from here (its first token came with the answer)."""
    request.state = LlmRequestState.GENERATION_IN_PROGRESS
    request.py_num_accepted_draft_tokens = 0
    request.py_rewind_len = 0


def _lows(levels):
    return [block for block, level in enumerate(levels) if level == 1]


# ---- both families: several chunks, one chunk, a second turn ---------------------------------------------------------

# family -> (first prompt, its chunks, blocks in gpu.lo when the method's step end ran after every chunk,
#            the same when the last step end comes after the snapshot, second prompt, its chunks)
SHAPES = {
    "dsa": dict(tokens=12 * 32 + 16, chunks=(160, 160, 80), low=list(range(2, 10)), low_held=list(range(2, 8)),
                more=10 * 32 + 26, more_chunks=(160, 186)),
    "dsv4": dict(tokens=4 * 128 + 88, chunks=(256, 256, 88), low=[1, 2], low_held=[1, 2],
                 more=400, more_chunks=(200, 200)),
}


@pytest.mark.parametrize("family", ["dsa", "dsv4"])
@pytest.mark.parametrize("step_end_after_snapshot", [False, True], ids=["overlap", "non-overlap"])
def test_several_chunks_then_a_second_turn(monkeypatch, errors, tmp_path, family, step_end_after_snapshot):
    """Turn 1: a prompt of three chunks; at the snapshot its blocks sit in both levels. Turn 2: the same
    conversation continued; the generation server holds turn 1 in its prefix tree (part of it in gpu.lo)
    and receives only the rest. In both: the same level and the same bytes on both servers, nothing
    converted; the context server's pages are released when the hand-over ends."""
    shape, kind = SHAPES[family], FAMILIES[family]
    block = kind.block
    trace = tmp_path / "trace"
    monkeypatch.setenv("TRTLLM_KV_LEVEL_MIX_TRACE", str(trace))  # the hand-over records of both servers
    pair = _Pair(monkeypatch, kind)
    try:
        group = pair.group
        context, generation = pair.context, pair.generation
        low_bytes = pair.context_tc._levels.low_pool(group).pool.slot_bytes
        assert pair.generation_tc._levels.low_pool(group).pool.slot_bytes == low_bytes
        locked_before = [_locked(context, 0), _locked(context, 1)]
        assert sum(locked_before[1]) == 0

        # ---- turn 1 ----
        first = list(range(1000, 1000 + shape["tokens"]))
        blocks = -(-len(first) // block)
        source = _context_request(1, first, _unique())
        tables = pair.prefill(source, shape["chunks"], step_end_after_snapshot=step_end_after_snapshot)
        expected_low = shape["low_held" if step_end_after_snapshot else "low"]
        context_levels = _page_levels(context, 1, blocks)
        assert _lows(context_levels[group]) == expected_low
        assert [b for b in range(blocks) if tables.low_block_ids_per_layer_groups[group][b] >= 0] == expected_low
        for other in context_levels:  # only the full-history group is ever in gpu.lo
            assert other == group or 1 not in context_levels[other]
            assert other == group or (tables.low_block_ids_per_layer_groups[other] == -1).all()
        assert sum(_locked(context, 1)) == len(expected_low)  # held by the request during the hand-over
        context_before = _conversions(context)
        generation_before = _conversions(generation)

        target = pair.answer(source, 2, first, source.py_disaggregated_params.disagg_request_id)
        assert lv.incoming_in_place_blocks(generation, target, 0)[group] == expected_low
        destination, state = pair.receive(target)
        assert state == COMPLETE, errors
        assert target.py_kv_transfer_verified is True
        (meta,) = pair.writes
        pages, nbytes = pair.travelled(meta, tables, destination)
        assert pages == _expected_pages(tables, destination)
        assert sorted(b for (g, b), level in pages.items() if g == group and level == "lo") == expected_low
        assert sorted(b for (g, b), level in pages.items() if g == group and level == "hi") == [
            b for b in range(blocks) if b not in expected_low
        ]
        assert nbytes["lo"] == len(expected_low) * low_bytes
        # What both servers recorded about it: the pages and the bytes per level, written equal to expected.
        records = [json.loads(line) for line in (tmp_path / "trace.handover.rank0.jsonl").read_text().splitlines()]
        sent, received = records
        counts = {"gpu.hi": sum(level == "hi" for level in pages.values()), "gpu.lo": len(expected_low)}
        unique_rid = target.py_disaggregated_params.disagg_request_id
        assert (sent["role"], sent["request"], sent["pages"]) == ("context", unique_rid, counts)
        assert sent["bytes"] == {"gpu.hi": nbytes["hi"], "gpu.lo": nbytes["lo"]}
        assert (received["role"], received["request"], received["pages"]) == ("generation", sent["request"], counts)
        assert received["expected_bytes"] == received["written_bytes"] == nbytes["hi"] + nbytes["lo"]
        assert received["verified"] is True and received["bytes"] == {"gpu.lo": nbytes["lo"]}
        # The same level on both servers, every layer group; nothing was encoded or decoded for it.
        assert _page_levels(generation, 2, blocks) == context_levels
        assert _conversions(context) == context_before and _conversions(generation) == generation_before
        # Committed where it arrived.
        pair.generation_tc.commit_blocks_for_reuse(target)
        torch.cuda.synchronize()
        info = generation.kv_cache_map[2].get_page_info(group)
        full = len(first) // block
        assert info["committed"][:full].all() and info["level"][:blocks].tolist() == context_levels[group]
        assert _conversions(generation) == generation_before
        pair.travelled(meta, tables, destination)  # the commit moved no byte

        # ---- the context server's pages are released when the hand-over ends ----
        assert source.state == LlmRequestState.DISAGG_CONTEXT_COMPLETE
        assert not context._level_mix_handover  # the hold ended with the last written byte
        context.free_resources(source)
        assert [_locked(context, 0), _locked(context, 1)] == locked_before
        generation.free_resources(target)

        # ---- turn 2: the conversation continues; both servers hold turn 1 ----
        del pair.writes[:]
        second = first + list(range(7000, 7000 + shape["more"]))
        blocks = -(-len(second) // block)
        source = _context_request(3, second, _unique())
        tables = pair.prefill(source, shape["more_chunks"], share_from=1)
        context_levels = _page_levels(context, 3, blocks)
        target = pair.answer(source, 4, second, source.py_disaggregated_params.disagg_request_id)
        generation_before = _conversions(generation)
        assert generation.prepare_disagg_gen_init(target)
        cache = generation.kv_cache_map[4]
        have = int(cache.num_committed_tokens) // block  # the blocks this server has (whole blocks)
        assert have == len(first) // block
        destination, state = pair.receive(target, admitted=True)
        assert state == COMPLETE, errors
        assert target.py_kv_transfer_verified is True
        (meta,) = pair.writes
        pages, nbytes = pair.travelled(meta, tables, destination)
        assert pages == _expected_pages(tables, destination)
        # Only the missing blocks travelled, each into the level it has on the context server.
        assert sorted(b for (g, b) in pages if g == group) == list(range(have, blocks))
        for (g, b), level in pages.items():
            assert (level == "lo") == (context_levels[g][b] == 1), (g, b)
        generation_levels = _page_levels(generation, 4, blocks)
        assert generation_levels[group][have:] == context_levels[group][have:]
        # What it had stays where it was (the levels of turn 1), whatever the context server has there now.
        assert _lows(generation_levels[group][:have]) == [b for b in expected_low if b < have]
        assert _conversions(generation) == generation_before
        pair.generation_tc.commit_blocks_for_reuse(target)
        context.free_resources(source)
        generation.free_resources(target)
        assert [_locked(context, 0), _locked(context, 1)] == locked_before
        assert sum(_locked(generation, 1)) == 0
    finally:
        pair.close()


@pytest.mark.parametrize("family", ["dsa", "dsv4"])
def test_one_chunk_goes_level_0_to_level_0_and_the_generation_server_lowers_it(monkeypatch, errors, family):
    """A prompt of one chunk: the hand-over starts before the method's step end, so every block is in
    level 0 at the snapshot and travels level 0 to level 0. The context server's step end then moves
    nothing of the request; the generation server's own method lowers the blocks afterwards, and so does
    the context server's once the hand-over has completed (the request's last step)."""
    shape, kind = SHAPES[family], FAMILIES[family]
    block = kind.block
    pair = _Pair(monkeypatch, kind)
    try:
        group = pair.group
        prompt = list(range(1000, 1000 + shape["tokens"]))
        blocks = -(-len(prompt) // block)
        source = _context_request(1, prompt, _unique())
        tables = pair.prefill(source, (len(prompt),), step_end_after_snapshot=True)
        context_levels = _page_levels(pair.context, 1, blocks)
        assert context_levels[group] == [0] * blocks  # the step end after the snapshot moved nothing
        assert lv.decode_level_list(source.py_kv_level_list)[0][group].tolist() == [0] * blocks
        target = pair.answer(source, 2, prompt, source.py_disaggregated_params.disagg_request_id)
        assert lv.incoming_in_place_blocks(pair.generation, target, 0)[group] == []
        before = _conversions(pair.generation)
        destination, state = pair.receive(target)
        assert state == COMPLETE, errors
        (meta,) = pair.writes
        pages, nbytes = pair.travelled(meta, tables, destination)
        assert pages == _expected_pages(tables, destination) and set(pages.values()) == {"hi"} and nbytes["lo"] == 0
        assert sorted(b for (g, b) in pages if g == group) == list(range(blocks))
        assert _page_levels(pair.generation, 2, blocks) == context_levels
        assert _conversions(pair.generation) == before
        # After the hand-over the generation server is an ordinary server: the step end of its first
        # pass lowers what the rule lowers (the request's committed prompt).
        pair.generation_tc.commit_blocks_for_reuse(target)
        pair.generation_method.update_resources(_context_batch([target]))
        torch.cuda.synchronize()
        assert _lows(_page_levels(pair.generation, 2, blocks)[group]) == shape["low"]
        assert _page_levels(pair.context, 1, blocks) == context_levels
        # The context server: the hold ended with the hand-over; when the executor frees the request (the
        # compression manager first, as main does) the method gets the request's last step and lowers what
        # the snapshot kept in level 0, for the requests that reuse this prompt here.
        assert source.state == LlmRequestState.DISAGG_CONTEXT_COMPLETE and not pair.context._level_mix_handover
        before = pair.context_method.last_steps
        pair.context_method.free_resources(source)
        torch.cuda.synchronize()
        assert pair.context_method.last_steps == before + 1
        assert _lows(_page_levels(pair.context, 1, blocks)[group]) == shape["low"]
        pair.context.free_resources(source)
    finally:
        pair.close()


def test_four_levels_a_host_below_both_gpu_levels(monkeypatch, errors):
    """Both servers with a host cache: four levels (gpu.hi, gpu.lo, host.hi, host.lo). The two compare the
    whole level list at first contact; the hand-over itself is between the GPU levels, as with two levels: a
    request that is handed over is running, so its pages are on the GPU."""
    pair = _Pair(monkeypatch, FAMILIES["dsa"], both={"host_bytes": 64 << 20})
    try:
        group = pair.group
        names = pair.context_tc._levels.names
        assert names == pair.generation_tc._levels.names and len(names) == 4 and names[:2] == ["gpu.hi", "gpu.lo"]
        assert {name.split(".")[0] for name in names[2:]} == {"host"}
        prompt = list(range(1000, 1000 + PROMPT_TOKENS))
        source = _context_request(1, prompt, _unique())
        tables = pair.prefill(source, CHUNKS)
        target = pair.answer(source, 2, prompt, source.py_disaggregated_params.disagg_request_id)
        before = _conversions(pair.generation)
        destination, state = pair.receive(target)
        assert state == COMPLETE, errors
        assert target.py_kv_transfer_verified is True
        (meta,) = pair.writes
        pages, _ = pair.travelled(meta, tables, destination)
        assert pages == _expected_pages(tables, destination)
        assert sorted(b for (g, b), level in pages.items() if level == "lo") == LOW
        assert sorted(b for (g, b), level in pages.items() if level == "hi") == HIGH
        assert _page_levels(pair.generation, 2, 13) == _page_levels(pair.context, 1, 13)
        assert _conversions(pair.generation) == before
        pair.generation_tc.commit_blocks_for_reuse(target)
        for block in range(13):
            pair.generation_pages.written[2, block] = pair.context_pages.written[1, block]
        pair.generation_pages.check([2], 13)
    finally:
        pair.close()


# ---- GLM-5.2's class, with known rows: what the generation server's own reader reads -------------------------------


def _first_turn(pair, generated=20):
    """Turn 1 on the DSA pair: the wire test's prompt (13 blocks, three chunks: blocks 2..9 in gpu.lo), the
    hand-over, the commit, then ``generated`` tokens on the generation server, whose own method lowers the
    blocks that leave its tail. Both requests end. Returns the tokens the generation server committed."""
    group = pair.group
    prompt = list(range(1000, 1000 + PROMPT_TOKENS))
    source = _context_request(1, prompt, _unique())
    tables = pair.prefill(source, CHUNKS)
    assert _lows(_block_levels(pair.context, source)) == LOW
    target = pair.answer(source, 2, prompt, source.py_disaggregated_params.disagg_request_id)
    destination, state = pair.receive(target)
    assert state == COMPLETE
    pair.travelled(pair.writes[-1], tables, destination)
    pair.generation_tc.commit_blocks_for_reuse(target)
    for block in range(13):  # what arrived is what the context server wrote
        pair.generation_pages.written[2, block] = pair.context_pages.written[1, block]
    pair.generation_pages.check([2], 13)
    arrived_low = list(pair.generation.kv_cache_map[2].get_in_place_page_indices(group))[:13]
    _begin_generation(target)
    for _ in range(generated):
        _generation_pass(pair.generation, pair.generation_method, target, write=pair.generation_pages.write_new_blocks)
    tokens = [int(token) for token in target.get_tokens(0)]
    levels = _block_levels(pair.generation, target)
    # A block that arrived in level 0 is lowered by the generation server's own passes once it leaves the
    # tail; one that arrived in gpu.lo is not touched (same slot, same bytes).
    assert _lows(levels) == list(range(2, (len(tokens) - 64) // BLOCK)) and len(_lows(levels)) > len(LOW)
    now_low = list(pair.generation.kv_cache_map[2].get_in_place_page_indices(group))[:13]
    assert [now_low[block] for block in LOW] == [arrived_low[block] for block in LOW]
    pair.generation_pages.check([2], len(levels))
    pair.context.free_resources(source)
    pair.generation.free_resources(target)
    del pair.writes[:]
    return tokens


def test_a_second_turn_receives_only_what_the_generation_server_does_not_have(monkeypatch, errors):
    """The generation server generated 20 tokens in turn 1 and lowered block 10 itself. Turn 2 continues
    from exactly those tokens: its match ends inside block 13 (a partial block), the context server has
    that block in gpu.lo by now, so it is received whole into gpu.lo. Blocks 0..12 are not received; the
    generation server reads its own pages there (blocks 11 and 12 in level 0 although the context server
    has them in gpu.lo), and what arrived, each through its own reader."""
    pair = _Pair(monkeypatch, FAMILIES["dsa"])
    try:
        group = pair.group
        context, generation = pair.context, pair.generation
        turn1 = _first_turn(pair)
        assert len(turn1) == PROMPT_TOKENS + 21  # the first token (it came with the answer) and 20 passes
        second = turn1 + list(range(7000, 7000 + 23 * BLOCK + 10 - len(turn1)))
        source = _context_request(3, second, _unique())
        tables = pair.prefill(source, (160, len(second) - PROMPT_TOKENS - 160), share_from=1)
        context_levels = _block_levels(context, source)[:24]
        assert _lows(context_levels) == list(range(2, 21))
        pair.context_pages.check([3], 24)

        target = pair.answer(source, 4, second, source.py_disaggregated_params.disagg_request_id)
        encoded = _conversions(generation)
        assert generation.prepare_disagg_gen_init(target)
        cache = generation.kv_cache_map[4]
        # The match ended inside block 13; the block arrives in gpu.lo, so it is received whole and the
        # request's reuse ends at the block boundary.
        assert int(cache.num_committed_tokens) == 13 * BLOCK
        destination, state = pair.receive(target, admitted=True)
        assert state == COMPLETE, errors
        assert target.py_kv_transfer_verified is True
        (meta,) = pair.writes
        pages, nbytes = pair.travelled(meta, tables, destination)
        assert pages == _expected_pages(tables, destination)
        assert {b: level for (g, b), level in pages.items()} == {
            **{block: "lo" for block in range(13, 21)},
            **{block: "hi" for block in (21, 22, 23)},
        }
        generation_levels = _block_levels(generation, target)[:24]
        assert _lows(generation_levels) == list(range(2, 11)) + list(range(13, 21))
        assert _conversions(generation) == encoded
        pair.generation_tc.commit_blocks_for_reuse(target)
        # Every block reads as what was written: its own for 0..12, the context server's for 13..23.
        for block in range(24):
            owner = (2, block) if block < 13 else None
            pair.generation_pages.written[4, block] = (
                pair.generation_pages.written[owner] if owner else pair.context_pages.written[3, block]
            )
        pair.generation_pages.check([4], 24)
        pair.context_pages.check([3], 24)
        # Its own method goes on: blocks 11 and 12 leave level 0 now; the arrived low pages stay.
        arrived = list(cache.get_in_place_page_indices(group))[:24]
        _begin_generation(target)
        _generation_pass(generation, pair.generation_method, target, write=pair.generation_pages.write_new_blocks)
        assert _lows(_block_levels(generation, target)[:24]) == list(range(2, 21))
        now = list(cache.get_in_place_page_indices(group))[:24]
        assert [now[block] for block in range(13, 21)] == [arrived[block] for block in range(13, 21)]
        pair.generation_pages.check([4], 24)
    finally:
        pair.close()


def test_a_prefix_that_ends_inside_a_low_block_is_received_from_the_block_boundary(monkeypatch, errors):
    """Another prompt shares 170 tokens with turn 1: on both servers the match ends inside block 5, which
    both hold in gpu.lo. Nothing is decoded on either: the reuse ends at the block boundary (160 tokens)
    and block 5 is received whole, in the level it has on the context server."""
    pair = _Pair(monkeypatch, FAMILIES["dsa"])
    try:
        group = pair.group
        context, generation = pair.context, pair.generation
        turn1 = _first_turn(pair)
        other = turn1[:170] + list(range(9000, 9000 + 130))  # 300 tokens: 9 blocks and 12 tokens
        source = _context_request(3, other, _unique())
        context_before = _conversions(context)
        tables = pair.prefill(source, (140,), share_from=1)
        assert int(context.kv_cache_map[3].num_committed_tokens) >= 160
        context_levels = _block_levels(context, source)[:10]
        assert _lows(context_levels) == [2, 3, 4, 5, 6]

        target = pair.answer(source, 4, other, source.py_disaggregated_params.disagg_request_id)
        before = _conversions(generation)
        assert generation.prepare_disagg_gen_init(target)
        assert int(generation.kv_cache_map[4].num_committed_tokens) == 5 * BLOCK
        destination, state = pair.receive(target, admitted=True)
        assert state == COMPLETE, errors
        (meta,) = pair.writes
        pages, _ = pair.travelled(meta, tables, destination)
        assert {b: level for (g, b), level in pages.items()} == {5: "lo", 6: "lo", 7: "hi", 8: "hi", 9: "hi"}
        assert _block_levels(generation, target)[:10] == context_levels
        assert _conversions(generation) == before  # nothing decoded, nothing encoded
        for manager in (context, generation):  # no low page was ever decoded on either server
            assert {name: count for name, count in _conversions(manager)[0].items() if "DECODE" in name} == {
                "DECODE_HIGH": 0,
                "DECODE_LOW": 0,
            }
        assert _conversions(context)[0]["ENCODE_LOW"] == context_before[0]["ENCODE_LOW"] + 2  # blocks 5 and 6
        pair.generation_tc.commit_blocks_for_reuse(target)
        for block in range(10):
            pair.generation_pages.written[4, block] = (
                pair.generation_pages.written[2, block] if block < 5 else pair.context_pages.written[3, block]
            )
        pair.generation_pages.check([4], 10)
    finally:
        pair.close()


def test_the_receiving_request_is_suspended_and_resumed_before_the_data_arrives(monkeypatch, errors):
    pair = _Pair(monkeypatch, FAMILIES["dsa"])
    try:
        group = pair.group
        generation = pair.generation
        prompt = list(range(1000, 1000 + PROMPT_TOKENS))
        source = _context_request(1, prompt, _unique())
        tables = pair.prefill(source, CHUNKS)
        target = pair.answer(source, 2, prompt, source.py_disaggregated_params.disagg_request_id)
        before = _conversions(generation)
        free = [_free(generation, 0), _free(generation, 1)]
        assert generation.prepare_disagg_gen_init(target)
        cache = generation.kv_cache_map[2]
        reserved = list(cache.get_in_place_page_indices(group))[:13]
        assert [block for block in range(13) if reserved[block] >= 0] == LOW
        assert sum(_free(generation, 1)) == sum(free[1]) - len(LOW)
        # Suspended (the scheduler does that under memory pressure), then admitted again.
        generation.suspend_request(target)
        assert not cache.is_active
        assert sum(_free(generation, 1)) == sum(free[1]) - len(LOW)  # the reservation is kept
        assert generation.prepare_disagg_gen_init(target)
        assert cache.is_active
        again = list(cache.get_in_place_page_indices(group))[:13]
        assert [block for block in range(13) if again[block] >= 0] == LOW
        assert sum(_free(generation, 1)) == sum(free[1]) - len(LOW)
        destination, state = pair.receive(target, admitted=True)
        assert state == COMPLETE, errors
        assert target.py_kv_transfer_verified is True
        (meta,) = pair.writes
        pages, _ = pair.travelled(meta, tables, destination)
        assert pages == _expected_pages(tables, destination) and len(pages) == 13
        assert _lows(_block_levels(generation, target)[:13]) == LOW
        assert _conversions(generation) == before
        pair.generation_tc.commit_blocks_for_reuse(target)
        for block in range(13):
            pair.generation_pages.written[2, block] = pair.context_pages.written[1, block]
        pair.generation_pages.check([2], 13)
    finally:
        pair.close()


def test_a_failed_transfer_releases_the_reserved_pages_and_commits_nothing(monkeypatch, errors):
    """The context server writes one gpu.lo page less than the generation server published: the request
    fails (default 6). Its reserved pages of both levels are free again and nothing of it is in the prefix
    tree; the context server's pages are released too."""
    pair = _Pair(monkeypatch, FAMILIES["dsa"])
    try:
        context, generation = pair.context, pair.generation
        low_bytes = pair.context_tc._levels.low_pool(pair.group).pool.slot_bytes

        def one_low_page_less(meta):
            assert int(meta.sizes[-1]) == low_bytes  # the gpu.lo pages are the last fragments of a write
            return dataclasses.replace(
                meta, src_ptrs=meta.src_ptrs[:-1], dst_ptrs=meta.dst_ptrs[:-1], sizes=meta.sizes[:-1]
            )

        pair.edit_write = one_low_page_less
        locked = [sum(_locked(context, 0)), sum(_locked(context, 1))]
        prompt = list(range(1000, 1000 + PROMPT_TOKENS))
        source = _context_request(1, prompt, _unique())
        pair.prefill(source, CHUNKS)
        target = pair.answer(source, 2, prompt, source.py_disaggregated_params.disagg_request_id)
        free = [_free(generation, 0), _free(generation, 1)]
        assert generation.prepare_disagg_gen_init(target)
        assert sum(_free(generation, 1)) == sum(free[1]) - len(LOW)
        assert sum(_free(generation, 0)) == sum(free[0]) - len(HIGH)
        del errors[:]
        _, state = pair.receive(target, admitted=True)
        assert state == FAILED
        assert NOT_VERIFIED in "\n".join(errors), errors
        # The executor ends a failed request: everything it reserved is free, nothing reached the tree.
        generation.free_resources(target)
        assert [_free(generation, 0), _free(generation, 1)] == free
        again = _request(9, prompt)
        assert generation.prepare_context(again)
        assert int(generation.kv_cache_map[9].num_committed_tokens) == 0
        generation.free_resources(again)
        context.free_resources(source)
        assert not context._level_mix_handover
        assert [sum(_locked(context, 0)), sum(_locked(context, 1))] == locked
    finally:
        pair.close()


# ---- two processes -------------------------------------------------------------------------------------------------
#
# Each server is a process of its own (its own level-mix switch, its own NIXL agent); the two talk through
# the transfer only. The test starts both with this file as a script and reads what they publish.

ROLE_TIMEOUT = 420


def _publish(path, payload):
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    os.replace(temporary, path)


def _await(path, seconds=ROLE_TIMEOUT, stop=None):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as handle:
                return json.load(handle)
        if stop is not None and os.path.exists(stop):
            raise SystemExit(f"stopped while waiting for {path}")
        time.sleep(0.05)
    raise SystemExit(f"{path} did not appear within {seconds} s")


def _log_lines():
    from tensorrt_llm.logger import logger

    lines = []
    for name in ("error", "warning"):
        original = getattr(logger, name)

        def keep(message, *args, _original=original, **kwargs):
            lines.append(str(message))
            return _original(message, *args, **kwargs)

        setattr(logger, name, keep)
    return lines


def _tables(chunk):
    low = chunk.low_block_ids_per_layer_groups
    return {
        "hi": [np.asarray(table).tolist() for table in chunk.block_ids_per_layer_groups],
        "lo": None if low is None else [np.asarray(table).tolist() for table in low],
    }


def _levels_summary(transceiver):
    levels = transceiver._levels
    return None if levels is None else {"method": levels.method, "params": levels.method_params, "names": levels.names}


def _role_context(work, family, options):
    """The context server: prefill, snapshot, answer; then serve the transfer until the peer is done."""
    lines = _log_lines()
    kind = FAMILIES[family]
    method, manager = kind.server(**options.get("context", {}))
    transceiver = _transceiver(manager)
    writes = []
    sender = transceiver._transfer_worker._sender
    build = sender._build_kv_write_meta

    def record(task, info):
        meta = build(task, info)
        writes.append(meta)
        return meta

    sender._build_kv_write_meta = record
    pages = _RawPages(manager, transceiver, 41)
    prompt = list(range(1000, 1000 + options["tokens"]))
    blocks = -(-len(prompt) // kind.block)
    request = _context_request(1, prompt, _unique())
    chunks = options["chunks"]
    for position, chunk in enumerate(chunks):
        _prefill_chunk(manager, request, chunk)
        batch = _context_batch([request])
        if method is not None:
            method.prepare_resources(batch)
        pages.write_new_blocks(1)
        request.move_to_next_context_chunk()
        manager.update_context_resources(batch)
        last = position == len(chunks) - 1
        if last:
            request.add_new_token(7, 0)
            transceiver.respond_and_send_async(request)  # the non-overlap loop: before the step end
        if method is not None:
            method.update_resources(batch)
        torch.cuda.synchronize()
    tables = transceiver._describe_local(request)
    level_list = request.py_kv_level_list
    held = sorted(manager._level_mix_handover or ())
    _publish(
        os.path.join(work, "context.json"),
        {
            "endpoint": get_ctx_info_endpoint(transceiver),
            "unique_rid": request.py_disaggregated_params.disagg_request_id,
            "prompt": prompt,
            "level_list": None if level_list is None else level_list.hex(),
            "levels": _levels_summary(transceiver),
            "page_levels": _page_levels(manager, 1, blocks),
            "tables": _tables(tables),
            "switch": bool(level_mix_switch.level_mix_enabled()),
        },
    )
    # Serve until the generation server has its result, then a little longer for the completion to settle.
    done = os.path.join(work, "generation.json")
    deadline = time.monotonic() + ROLE_TIMEOUT
    settle_until = None
    while time.monotonic() < deadline:
        transceiver.check_context_transfer_status(0, mark_complete=True)
        if request.state != LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS:
            break
        if os.path.exists(done):
            settle_until = settle_until or time.monotonic() + 5
            if time.monotonic() > settle_until:
                break
        time.sleep(0.02)
    torch.cuda.synchronize()
    written = []
    for meta in writes:
        for src, dst, size in zip(meta.src_ptrs.tolist(), meta.dst_ptrs.tolist(), meta.sizes.tolist()):
            level, group, block = _locate(transceiver, tables, src)
            digest = hashlib.sha256(_span(src, size).cpu().numpy().tobytes()).hexdigest()
            written.append({"level": level, "group": group, "block": block, "dst": dst, "size": size, "sha256": digest})
    held_after_the_transfer = sorted(manager._level_mix_handover or ())
    manager.free_resources(request)
    _publish(
        os.path.join(work, "context-done.json"),
        {
            "state": str(request.state),
            "written": written,
            "page_levels_after": None,
            "held_during": held,
            "held_after_the_transfer": held_after_the_transfer,
            "held_after": sorted(manager._level_mix_handover or ()),
            "log": lines,
        },
    )
    _await(os.path.join(work, "generation-done.json"), stop=os.path.join(work, "STOP"))
    _shutdown(transceiver, manager)


def _role_generation(work, family, options):
    """The generation server: allocate by the answer, receive, check every byte the context server wrote."""
    lines = _log_lines()
    kind = FAMILIES[family]
    method, manager = kind.server(**options.get("generation", {}))
    transceiver = _transceiver(manager)
    answer = _await(os.path.join(work, "context.json"), stop=os.path.join(work, "STOP"))
    prompt = answer["prompt"]
    blocks = -(-len(prompt) // kind.block)
    level_list = None if answer["level_list"] is None else bytes.fromhex(answer["level_list"])
    target = _generation_request(2, prompt, answer["unique_rid"], 1, answer["endpoint"], level_list)
    result = {"levels": _levels_summary(transceiver), "switch": bool(level_mix_switch.level_mix_enabled())}
    before = _conversions(manager) if manager._level_mix_mover is not None else None
    result["refusal"] = lv.incoming_refusal(manager, target) if level_mix_switch.level_mix_enabled() else None
    admitted = result["refusal"] is None and bool(manager.prepare_disagg_gen_init(target))
    result["admitted"] = admitted
    destination = None
    if admitted:
        target.context_current_position = target.prompt_len
        target.add_new_token(target.prompt_len, 0)
        destination = transceiver._describe_local(target)
        transceiver.request_and_receive_async(target)
        deadline = time.monotonic() + options.get("receive_seconds", 120)
        while time.monotonic() < deadline and target.state == IN_PROGRESS:
            transceiver.check_gen_transfer_status(0)
            time.sleep(0.02)
        torch.cuda.synchronize()
        result.update(
            state=str(target.state),
            verified=getattr(target, "py_kv_transfer_verified", None),
            tables=_tables(destination),
            page_levels=_page_levels(manager, 2, blocks),
            conversions_unchanged=None if before is None else _conversions(manager) == before,
        )
    result["log"] = list(lines)
    _publish(os.path.join(work, "generation.json"), result)
    done = _await(os.path.join(work, "context-done.json"), stop=os.path.join(work, "STOP"))
    check = {"fragments": 0, "wrong_bytes": [], "wrong_place": [], "bytes": {"hi": 0, "lo": 0}}
    if destination is not None and target.state == COMPLETE:
        for item in done["written"]:
            check["fragments"] += 1
            check["bytes"][item["level"]] += item["size"]
            digest = hashlib.sha256(_span(item["dst"], item["size"]).cpu().numpy().tobytes()).hexdigest()
            if digest != item["sha256"]:
                check["wrong_bytes"].append(item)
            if list(_locate(transceiver, destination, item["dst"])) != [item["level"], item["group"], item["block"]]:
                check["wrong_place"].append(item)
        transceiver.commit_blocks_for_reuse(target)
        torch.cuda.synchronize()
        check["page_levels_committed"] = _page_levels(manager, 2, blocks)
        full = len(prompt) // kind.block
        groups = len(manager.impl.get_life_cycle_pool_group_indices(CacheLevel(0)))
        check["committed"] = {
            group: manager.kv_cache_map[2].get_page_info(group)["committed"][:full].tolist() for group in range(groups)
        }
    _publish(os.path.join(work, "generation-done.json"), check)
    _shutdown(transceiver, manager)


def _run_pair(tmp_path, family, options):
    """Start both servers, wait for both, return what they published (a dict per file)."""
    work = str(tmp_path)
    environment = dict(os.environ)  # the script's own directory is first on its sys.path: the helper modules
    processes = []
    for role in ("context", "generation"):
        log = open(os.path.join(work, f"{role}.log"), "w")
        command = [sys.executable, os.path.abspath(__file__), role, work, family, json.dumps(options)]
        processes.append((role, subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment), log))
    deadline = time.monotonic() + ROLE_TIMEOUT + 60
    try:
        while time.monotonic() < deadline and any(process.poll() is None for _, process, _ in processes):
            if any(process.poll() not in (None, 0) for _, process, _ in processes):
                break
            time.sleep(0.2)
    finally:
        with open(os.path.join(work, "STOP"), "w"):
            pass
        for _, process, log in processes:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.terminate()
            log.close()
    codes = {role: process.returncode for role, process, _ in processes}
    published = {}
    for name in ("context", "generation", "context-done", "generation-done"):
        path = os.path.join(work, f"{name}.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as handle:
                published[name] = json.load(handle)
    tails = {}
    for role in ("context", "generation"):
        with open(os.path.join(work, f"{role}.log"), encoding="utf-8", errors="replace") as handle:
            tails[role] = handle.read()[-3000:]
    for name, payload in published.items():  # shown by pytest when the test fails
        text = json.dumps({key: value for key, value in payload.items() if key not in ("prompt", "written")})
        print(f"--- {name}: {text[:6000]}")
    for role, tail in tails.items():
        print(f"--- the end of the {role} server's output:\n{tail}")
    assert codes == {"context": 0, "generation": 0} and len(published) == 4, (codes, sorted(published))
    return published


@pytest.mark.parametrize("family", ["dsa", "dsv4"])
def test_two_processes_blocks_in_both_levels(tmp_path, family):
    """Two server processes on one GPU, a prompt of three chunks: gpu.lo pages and level-0 pages arrive
    in one transfer, each in its level, with the bytes the context server holds."""
    shape = SHAPES[family]
    out = _run_pair(tmp_path, family, {"tokens": shape["tokens"], "chunks": list(shape["chunks"])})
    context, generation = out["context"], out["generation"]
    done, check = out["context-done"], out["generation-done"]
    group = 0 if family == "dsa" else None
    low = shape["low_held"]
    assert context["levels"] == generation["levels"] and context["levels"]["method"] == "first_last_n"
    lows = {int(g): _lows(levels) for g, levels in context["page_levels"].items()}
    (history,) = [g for g, blocks in lows.items() if blocks]
    assert lows[history] == low and (group is None or history == group)
    assert generation["admitted"] and generation["state"] == str(COMPLETE), generation["log"]
    assert generation["verified"] is True and generation["conversions_unchanged"] is True
    assert generation["page_levels"] == context["page_levels"]  # the same level, every layer group
    assert check["wrong_bytes"] == [] and check["wrong_place"] == [] and check["fragments"] == len(done["written"]) > 0
    travelled = {(item["group"], item["block"]): item["level"] for item in done["written"]}
    assert sorted(block for (g, block), level in travelled.items() if level == "lo") == low
    blocks = -(-shape["tokens"] // FAMILIES[family].block)
    assert sorted(block for (g, block), level in travelled.items() if g == history and level == "hi") == [
        block for block in range(blocks) if block not in low
    ]
    assert check["page_levels_committed"] == context["page_levels"] and all(check["committed"][str(history)])
    assert done["state"] == str(LlmRequestState.DISAGG_CONTEXT_COMPLETE)
    assert done["held_during"] == [1] and done["held_after_the_transfer"] == [] and done["held_after"] == []


def test_two_processes_one_chunk(tmp_path):
    shape = SHAPES["dsa"]
    out = _run_pair(tmp_path, "dsa", {"tokens": shape["tokens"], "chunks": [shape["tokens"]]})
    context, generation, check = out["context"], out["generation"], out["generation-done"]
    assert _lows(context["page_levels"]["0"]) == []
    assert generation["state"] == str(COMPLETE) and generation["verified"] is True, generation["log"]
    assert generation["page_levels"] == context["page_levels"]
    assert check["wrong_bytes"] == [] and check["wrong_place"] == [] and check["bytes"]["lo"] == 0
    assert check["fragments"] > 0


NOT_ALIGNED = {
    # case -> (the context server, the generation server, who says it, the sentence)
    "another_n": (
        {},
        {"method": {"algorithm": "first_last_n", "first_n": 128, "last_n": 64}},
        "generation",
        "cache levels are not aligned: parameter 'first_n' of the level method 'first_last_n' is 128 here and "
        "64 on the peer.",
    ),
    "generation_without_block_reuse": (
        {},
        {"block_reuse": False},
        "generation",
        "cache levels are not aligned: this server has no low-precision GPU level (gpu.lo) and its peer has one.",
    ),
    "context_without_block_reuse": (
        {"block_reuse": False},
        {},
        "generation",
        "cache levels are not aligned: the peer has no low-precision GPU level (gpu.lo) and this server has one.",
    ),
    "context_without_a_method": (
        {"method": None},
        {},
        "generation",
        "cache levels are not aligned: the peer has no low-precision GPU level (gpu.lo) and this server has one.",
    ),
    "generation_without_a_method": (
        {},
        {"method": None},
        "generation",
        "cache levels are not aligned: this server has no low-precision GPU level (gpu.lo) and its peer has one.",
    ),
}


@pytest.mark.parametrize("case", sorted(NOT_ALIGNED))
def test_two_processes_that_are_not_aligned_are_refused_with_the_reason(tmp_path, case, record_property):
    """Defaults 5, 7 and 8: two servers that are not aligned. The request fails on the generation server, at
    its first contact with the context server, and one sentence there names the difference; also when the
    generation server has no level method at all (nothing configured: it still reads the level table the
    peer describes itself with)."""
    context_options, generation_options, who, sentence = NOT_ALIGNED[case]
    shape = SHAPES["dsa"]
    out = _run_pair(
        tmp_path,
        "dsa",
        {
            "tokens": shape["tokens"],
            "chunks": list(shape["chunks"]),
            "context": context_options,
            "generation": generation_options,
            "receive_seconds": 90,
        },
    )
    generation, done = out["generation"], out["context-done"]
    record_property("generation", json.dumps({k: generation.get(k) for k in ("admitted", "state", "switch")}))
    said = "\n".join((generation if who == "generation" else done)["log"])
    assert sentence in said, (generation, done["log"])
    assert generation["admitted"] and generation["state"] == str(FAILED), generation
    assert f"context peer at '{out['context']['endpoint']}' is incompatible" in said
    assert out["generation-done"]["fragments"] == 0 and done["written"] == []


if __name__ == "__main__":
    _role, _work, _family, _options = sys.argv[1:5]
    {"context": _role_context, "generation": _role_generation}[_role](_work, _family, json.loads(_options))

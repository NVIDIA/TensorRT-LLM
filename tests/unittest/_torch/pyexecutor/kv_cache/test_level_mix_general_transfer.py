# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix: the level API over the general native calls (``level_api.USE_NATIVE_GENERAL``).

``transfer`` (every pair a method defined; running and suspended requests), ``transfer_reuse`` (pages of the
reuse tree), ``transfer_queued`` (the next pages of an eviction queue), the page information, the priority /
retention hints and the exact pressure event go to the general native calls. On the real manager classes of the
two models that count: ``DSACacheManagerV2`` (GLM-5.2) and ``DeepseekV4CacheManager`` (DeepSeek-V4-Flash).

The methods of these tests are tiny classes that DECLARE cells and decide nothing by themselves; the tests call
``transfer`` in their place. They are named by the configuration, so their cells are in the manager's matrix
(Python and native) before the manager is built.
"""

import pytest
import torch
from test_level_mix_capacity import (
    BLOCK,
    _dsa_manager,
    _finish_context_step,
    _Pages,
    _prefill_chunk,
    _request,
)
from test_level_mix_config import _dsv4_manager, _kv
from test_level_mix_modes import TOKENS, _dsv4_finish_context_step, _dsv4_prefill, _dsv4_request

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_record_codec as codec
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_methods import (
    KvLevelPolicy,
    ManagerLevelApi,
    PageStatus,
    TransferResult,
    register_level_policy,
    unregister_level_policy,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_methods import level_api
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_switch
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring
from tensorrt_llm._utils import is_sm_100f
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, ReuseScope
from tensorrt_llm.runtime.kv_cache_manager_v2 import TransferResult as NativeResult

needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(), reason="a CUDA GPU of the SM100 family is required"
)
ENV = level_mix_switch.LEVEL_MIX_ENV
MOVED, ALREADY_THERE = TransferResult.MOVED, TransferResult.ALREADY_THERE
BUSY, NO_SPACE = TransferResult.BUSY, TransferResult.NO_SPACE
NOT_ALLOWED, NO_PAGE = TransferResult.NOT_ALLOWED, TransferResult.NO_PAGE


class Declares(KvLevelPolicy):
    """Defines gpu.hi -> gpu.lo (algorithm, quantize) and decides nothing: the test calls ``transfer``."""

    requires_levels = ("gpu.lo",)
    requires_transfers = (("gpu.hi", "gpu.lo"),)

    def __init__(self, config, *, selection_source=None, **kwargs):
        super().__init__(config, **kwargs)


class MovesUp(Declares):
    """Also DEFINES gpu.lo -> gpu.hi (algorithm, decode): a low page moved up again on purpose."""

    requires_transfers = (("gpu.hi", "gpu.lo"), ("gpu.lo", "gpu.hi"))


class Offloads(Declares):
    """Also declares the pressure cell gpu.lo -> host.lo: it may send low pages to the host itself (both)."""

    requires_transfers = (("gpu.hi", "gpu.lo"), ("gpu.lo", "host.lo"))


class Listens(Declares):
    """Keeps every pressure event it is told."""

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self.events = []

    def on_level_pressure(self, event, **kwargs):
        self.events.append(event)


METHODS = {"sd_declares": Declares, "sd_moves_up": MovesUp, "sd_offloads": Offloads, "sd_listens": Listens}


@pytest.fixture(autouse=True)
def clean_switch(monkeypatch):
    """Every test starts without the variable, with the test methods registered, and gives both back."""
    for name in (ENV, wiring.LOW_FRACTION_ENV, wiring.TRACE_ENV, wiring.SHORT_SEQ_MHA_ENV, wiring.CHECK_ENV):
        monkeypatch.delenv(name, raising=False)
    level_mix_switch.apply_level_mix_config(None, reset=True)
    for name, cls in METHODS.items():
        register_level_policy(name, cls)
    yield
    for name in METHODS:
        unregister_level_policy(name)
    level_mix_switch.apply_level_mix_config(None, reset=True)


def _level_mix(key, gpu=0.5, **fields):
    return {"mode": "policy", "gpu_lo_fraction": gpu, "policy": {"name": "registered", "key": key}, **fields}


class _Dsa:
    """Drives a ``DSACacheManagerV2`` (2 layers, FP8 latent of 576 bytes, indexer keys; blocks of 32 tokens)."""

    name = "DSACacheManagerV2"
    block = BLOCK

    def manager(self, level_mix, host_bytes=0, max_tokens=1536):
        return _dsa_manager(
            kv_cache_config=_kv(level_mix, max_tokens=max_tokens, host_bytes=host_bytes),
            cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
            max_batch_size=4,
        )

    def request(self, request_id, tokens):
        return _request(request_id, tokens)

    def prefill(self, manager, request):
        _prefill_chunk(manager, request, request.prompt_len)

    def commit(self, manager, request):
        _finish_context_step(manager, [request])


class _Dsv4:
    """Drives a ``DeepseekV4CacheManager`` (compress ratios 1 / 4 / 128; blocks of 128 tokens; its
    sliding-window caches and compressor state are layer groups that are never read in gpu.lo)."""

    name = "DeepseekV4CacheManager"
    block = TOKENS

    def manager(self, level_mix, host_bytes=0, max_tokens=8192):
        return _dsv4_manager(
            _kv(level_mix, max_tokens=max_tokens, host_bytes=host_bytes, event_buffer_max_size=0),
            codec.LevelMixRecordCodecProvider(),
        )

    def request(self, request_id, tokens):
        return _dsv4_request(request_id, tokens)

    def prefill(self, manager, request):
        _dsv4_prefill(manager, request)

    def commit(self, manager, request):
        _dsv4_finish_context_step(manager, request, request.prompt_len)


FAMILIES = {"dsa": _Dsa(), "dsv4": _Dsv4()}
families = pytest.mark.parametrize("family", list(FAMILIES))


def _api(manager):
    api = manager._level_mix_mover.policy.kv
    assert isinstance(api, ManagerLevelApi) and level_api.USE_NATIVE_GENERAL
    assert api.native_backing()["transfer"].startswith("native (the general calls")
    return api


def _moved(native):
    """``{(src, dst, cause): pages}`` of the native counters, over the layer groups."""
    moved = {}
    for src, dst, _, cause, pages in native.get_level_counters()["moved"]:
        key = (int(src), int(dst), str(cause))
        moved[key] = moved.get(key, 0) + int(pages)
    return moved


def _free_slots(manager, level, group):
    native = manager.impl
    pool_group = int(native.get_life_cycle_pool_group_indices(CacheLevel(level))[group])
    return int(native.get_storage_statistics(CacheLevel(level))[pool_group].free)


def _prompt(request_id, blocks, block, extra=0):
    return [100000 * request_id + token for token in range(blocks * block + extra)]


def _spy_on_the_old_moves(monkeypatch):
    """Record every call of the first native version's window moves (through the runtime or the level API)."""
    calls = []
    for owner, name in (
        (wiring.LevelMixMover, "move_outside_window"),
        (wiring.LevelMixMover, "move_shared_outside_window"),
        (ManagerLevelApi, "_window_move"),
        (ManagerLevelApi, "_shared_window_move"),
    ):
        def spy(self, *args, _name=name, **kwargs):
            calls.append(_name)
            raise AssertionError(f"the old native move {_name} was called")

        monkeypatch.setattr(owner, name, spy)
    return calls


@needs_gpu
@families
def test_each_of_the_six_transfer_results_and_the_cause_in_the_native_counters(family, monkeypatch):
    """gpu.hi + gpu.lo. NOT_ALLOWED (a block a request still writes; a cell nobody defined), MOVED,
    ALREADY_THERE, NO_PAGE, BUSY (a block another running holder locked against moves; by default the method
    that asks moves a block several running requests hold, once, and the others read it at its new level);
    NO_SPACE is ``test_no_space_and_what_evict_does``. A suspended request's blocks move too.
    Every page that moved is counted under cause ALGORITHM, none under another cause, and none of the first
    native version's move calls is made."""
    drive = FAMILIES[family]
    old_moves = _spy_on_the_old_moves(monkeypatch)
    manager = drive.manager(_level_mix("sd_declares"))
    try:
        native = manager.impl
        api = _api(manager)
        group = api.default_layer_group()
        assert api.matrix.rows() == [[".", "A enc"], ["-", "."]]
        blocks = 6
        first = drive.request(1, _prompt(1, blocks, drive.block, extra=5))
        drive.prefill(manager, first)
        # Nothing is committed yet: a block a request still writes cannot move.
        assert api.transfer({first: [1, 2]}, "gpu.lo") == {1: [NOT_ALLOWED, NOT_ALLOWED]}
        drive.commit(manager, first)
        info = api.blocks(first)
        assert info.missing == () and info.level.tolist()[:blocks] == [0] * blocks
        assert info.committed[:blocks].all() and info.full[:blocks].all() and info.locked_by_caller[:blocks].all()
        assert (info.status[:blocks] == PageStatus.LOCKED.value).all() and (info.priority[:blocks] >= 0).all()
        # Blocks 3 and 1 (the order asked is kept); block 6 is committed and not full; block 9 does not exist.
        assert api.transfer({first: [3, 1, blocks, 9]}, "gpu.lo") == {1: [MOVED, MOVED, NOT_ALLOWED, NO_PAGE]}
        assert api.blocks(first).level.tolist()[:blocks] == [0, 1, 0, 1, 0, 0]
        assert api.transfer({1: [1, 2]}, "gpu.lo") == {1: [ALREADY_THERE, MOVED]}
        # A cell nobody defined: a low page is not moved up again. The Python matrix says so, and so does the
        # native manager when it is asked directly.
        assert api.transition("gpu.lo", "gpu.hi") == ("forbidden", "decode")
        assert api.transfer({1: [1, 3]}, "gpu.hi", layer_groups=[group]) == {1: [NOT_ALLOWED, NOT_ALLOWED]}
        cache = manager.kv_cache_map[1]
        refused = native.transfer_blocks([cache], [[1, 3]], CacheLevel(0), layer_group_ids=[group])
        assert refused == [[NativeResult.NOT_ALLOWED] * 2]
        assert api.blocks(first).level.tolist()[:blocks] == [0, 1, 1, 1, 0, 0]
        assert _moved(native) == {(0, 1, "ALGORITHM"): 3}

        # A second running request shares the prompt's pages.
        second = drive.request(2, _prompt(1, blocks, drive.block, extra=5) + [7, 8, 9])
        drive.prefill(manager, second)
        drive.commit(manager, second)
        assert api.blocks(second).level.tolist()[:blocks] == [0, 1, 1, 1, 0, 0]
        # A block several running requests hold. A holder may lock it against moves others ask for (off by
        # default): BUSY, and the native manager says the same when it is asked for one holder alone.
        assert api.set_move_lock(first, [4]) == 1
        assert api.transfer({2: [4]}, "gpu.lo") == {2: [BUSY]}
        assert native.transfer_blocks([manager.kv_cache_map[2]], [[4]], CacheLevel(1)) == [[NativeResult.BUSY]]
        assert api.blocks(first).level.tolist()[4] == 0 and api.blocks(second).level.tolist()[4] == 0
        assert api.set_move_lock(first, [4], locked=False) == 1
        # The default: the method that asks moves the block; the page moves once and the other holder, which
        # was not named, reads it in gpu.lo from its next step.
        before = _free_slots(manager, 1, group)
        assert api.transfer({2: [4]}, "gpu.lo") == {2: [MOVED]}
        assert _free_slots(manager, 1, group) == before - 1
        assert api.blocks(first).level.tolist()[4] == 1 and api.blocks(second).level.tolist()[4] == 1
        assert int(manager.kv_cache_map[1].get_in_place_page_indices(group)[4]) >= 0
        assert _moved(native) == {(0, 1, "ALGORITHM"): 4}
        manager.free_resources(second)

        # A suspended request: its pages are visible (held, not locked) and its blocks move too.
        manager.suspend_request(first)
        info = api.blocks(first)
        assert info.missing == () and not info.locked_by_caller.any()
        assert (info.status[:blocks] == PageStatus.HELD.value).all()
        assert api.transfer({1: [0]}, "gpu.lo") == {1: [MOVED]}
        assert _moved(native) == {(0, 1, "ALGORITHM"): 5}
        manager.free_resources(first)

        # Whatever moved in this test moved on purpose: one cause, one cell.
        moved = _moved(native)
        assert moved == {(0, 1, "ALGORITHM"): 5}, moved
        state = manager._level_mix_mover.state()
        assert state["migration_op_pages"]["ENCODE_LOW"] == 5 and state["migration_op_pages"]["DECODE_LOW"] == 0
        assert state["moved_by_cause"] == {"gpu.hi->gpu.lo": {"ALGORITHM": 5}} and "return_fallback_pages" not in state
        # The runtime's own counters: blocks the callers were answered MOVED for, and the one call that moved a
        # page two running requests hold.
        assert state["pages_moved"] == 5 and state["move_calls"] >= 4 and state["shared_move_calls"] == 1
        assert not old_moves
        print(f"\n[{drive.name}] transfer results: moved by cause {moved}; runtime state {state['moved_by_cause']}")
    finally:
        manager.shutdown()


@needs_gpu
@families
def test_no_space_and_what_evict_does(family):
    """A small gpu.lo. Finished requests leave their pages in it (unlocked, not free) until it has no free
    slot; a transfer that may only take free slots (``evict=False``) then answers NO_SPACE, block by block in
    the order given, and with ``evict`` (the default) the level makes room the old way: it ends its chain here,
    so pages nobody holds are dropped. Nothing waits and nothing is decoded."""
    drive = FAMILIES[family]
    manager = drive.manager(_level_mix("sd_declares", gpu=0.05))
    try:
        native = manager.impl
        api = _api(manager)
        group = api.default_layer_group()
        blocks = 6
        slots = _free_slots(manager, 1, group)
        request_id = 10
        while _free_slots(manager, 1, group) > 0:
            assert request_id < 10 + slots + 2, "gpu.lo never filled"
            filler = drive.request(request_id, _prompt(request_id, blocks, drive.block))
            drive.prefill(manager, filler)
            drive.commit(manager, filler)
            answers = api.transfer({filler: list(range(blocks - 1))}, "gpu.lo", evict=False)[request_id]
            # What fits moves, in the order given; the rest stays where it is.
            assert set(answers) <= {MOVED, NO_SPACE} and answers == sorted(answers, key=lambda a: a is NO_SPACE)
            manager.free_resources(filler)
            request_id += 1
        last = drive.request(300, _prompt(300, blocks, drive.block))
        drive.prefill(manager, last)
        drive.commit(manager, last)
        assert api.transfer({last: [1, 2]}, "gpu.lo", evict=False) == {300: [NO_SPACE, NO_SPACE]}
        assert api.blocks(last).level.tolist()[:3] == [0, 0, 0]

        def dropped_from_gpu_lo():
            return sum(int(count) for level, _, count in native.get_level_counters()["dropped"] if int(level) == 1)

        before = dropped_from_gpu_lo()
        assert api.transfer({last: [1, 2]}, "gpu.lo") == {300: [MOVED, MOVED]}
        assert dropped_from_gpu_lo() - before >= 2
        assert api.blocks(last).level.tolist()[:3] == [0, 1, 1]
        manager.free_resources(last)
        moved = _moved(native)
        assert set(moved) == {(0, 1, "ALGORITHM")} and moved[(0, 1, "ALGORITHM")] == slots + 2, (moved, slots)
        assert manager._level_mix_mover.state()["migration_op_pages"]["DECODE_LOW"] == 0
        print(f"\n[{drive.name}] gpu.lo of {slots} pages filled by {request_id - 10} finished requests; {moved}")
    finally:
        manager.shutdown()


@needs_gpu
@families
def test_a_method_that_defines_gpu_lo_to_gpu_hi_moves_a_low_page_up(family):
    """A method that DEFINES gpu.lo -> gpu.hi (algorithm, decode) moves a low page up again: the cell is in the
    native matrix, the page is decoded once, counted under cause ALGORITHM, and the request reads it in gpu.hi.
    The same call on a manager whose method does not define the cell is answered NOT_ALLOWED
    (``test_each_of_the_six_transfer_results...``)."""
    drive = FAMILIES[family]
    manager = drive.manager(_level_mix("sd_moves_up"))
    try:
        native = manager.impl
        api = _api(manager)
        assert api.matrix.rows() == [[".", "A enc"], ["A dec", "."]]
        assert native.transition(CacheLevel(1), CacheLevel(0))[0].name == "ALGORITHM"
        assert api.transfer_allowed("gpu.lo", "gpu.hi")
        blocks = 6
        pages = _Pages(manager, 20261241) if family == "dsa" else None
        request = drive.request(1, _prompt(1, blocks, drive.block, extra=5))
        drive.prefill(manager, request)
        if pages is not None:
            pages.write_new_blocks(1)
        drive.commit(manager, request)
        assert api.transfer({request: [1, 2, 3]}, "gpu.lo") == {1: [MOVED] * 3}
        assert api.blocks(request).level.tolist()[:blocks] == [0, 1, 1, 1, 0, 0]
        if pages is not None:
            pages.check([1], blocks)
        # Up again: blocks 1 and 3; block 2 stays low; block 0 is there already.
        group = api.default_layer_group()
        assert api.transfer({request: [0, 1, 3]}, "gpu.hi", layer_groups=[group]) == {1: [ALREADY_THERE, MOVED, MOVED]}
        assert api.blocks(request).level.tolist()[:blocks] == [0, 0, 1, 0, 0, 0]
        moved = _moved(native)
        assert moved == {(0, 1, "ALGORITHM"): 3, (1, 0, "ALGORITHM"): 2}, moved
        ops = manager._level_mix_mover.state()["migration_op_pages"]
        assert ops["ENCODE_LOW"] == 3 and ops["DECODE_LOW"] == 2, ops
        if pages is not None:
            # A page that was encoded and decoded holds the decode of its records: the RoPE bytes and the
            # indexer keys are unchanged (exact=False compares those), and every block is in exactly one level.
            table0, table1 = pages.check([1], blocks, exact=False)
            assert [int(table1[0, block]) >= 0 for block in range(blocks)] == [False, False, True, False, False, False]
        manager.free_resources(request)
        print(f"\n[{drive.name}] a low page moved up: moved by cause {moved}; conversions {ops}")
    finally:
        manager.shutdown()


@needs_gpu
@families
def test_a_method_that_declares_a_pressure_cell_may_transfer_along_it(family):
    """gpu.hi, gpu.lo, host.hi, host.lo. gpu.lo -> host.lo is memory pressure's cell (base default). A method
    that declares it gets BOTH and may send low pages to the host itself: blocks of a suspended request
    (``transfer``), pages of the reuse tree (``transfer_reuse``), the next pages of gpu.lo's eviction queue
    (``transfer_queued``). Without the declaration each is NOT_ALLOWED / 0. A running request's block is
    refused either way: it could not read the page on the host."""
    drive = FAMILIES[family]
    blocks = 6
    for key, declared in (("sd_declares", False), ("sd_offloads", True)):
        level_mix_switch.apply_level_mix_config(None, reset=True)
        manager = drive.manager(_level_mix(key, host_lo_fraction=0.5), host_bytes=1 << 30)
        try:
            native = manager.impl
            api = _api(manager)
            group = api.default_layer_group()
            assert api.level_names == ("gpu.hi", "gpu.lo", "host.hi", "host.lo")
            assert api.transition("gpu.lo", "host.lo") == ("both" if declared else "pressure", "copy")
            assert native.transition(CacheLevel(1), CacheLevel(3))[0].name == ("BOTH" if declared else "PRESSURE")
            first = drive.request(1, _prompt(1, blocks, drive.block, extra=5))
            drive.prefill(manager, first)
            drive.commit(manager, first)
            assert api.transfer({first: [1, 2, 3, 4]}, "gpu.lo") == {1: [MOVED] * 4}
            # Running: it reads these pages in gpu.lo and could not read them on the host.
            assert api.transfer({first: [1]}, "host.lo", layer_groups=[group]) == {1: [NOT_ALLOWED]}
            # Suspended: the cell decides.
            manager.suspend_request(first)
            answers = api.transfer({1: [1, 2]}, "host.lo", layer_groups=[group])
            assert answers == {1: [MOVED, MOVED] if declared else [NOT_ALLOWED, NOT_ALLOWED]}
            levels = api.blocks(first).level.tolist()[:blocks]
            assert levels == ([0, 3, 3, 1, 1, 0] if declared else [0, 1, 1, 1, 1, 0])
            manager.free_resources(first)  # its pages stay in the reuse tree
            # The reuse tree: the pages of the prompt, where they are; then the two that are still in gpu.lo.
            scope, tokens = ReuseScope(lora_id=None), list(first.get_tokens(0))[: blocks * drive.block]
            tree = api.reuse_blocks(scope, tokens, group)
            assert tree.missing == () and tree.level.tolist()[:5] == levels[:5]
            assert (tree.status[:5] == PageStatus.DROPPABLE.value).all()
            queued = api.queued_pages("gpu.lo", group)
            assert queued.missing == () and len(queued) == (2 if declared else 4) and queued.queued.all()
            assert api.transfer_queued("gpu.lo", group, 1, "host.lo") == (1 if declared else 0)
            answers = api.transfer_reuse(scope, tokens, "host.lo", layer_groups=[group])
            in_low = [block for block, level in enumerate(api.reuse_blocks(scope, tokens, group).level.tolist()) if level == 1]
            if declared:
                assert MOVED in answers and not in_low, (answers, in_low)
                moved = _moved(native)
                assert moved == {(0, 1, "ALGORITHM"): 4, (1, 3, "ALGORITHM"): 4}, moved
                ops = manager._level_mix_mover.state()["migration_op_pages"]
                assert ops["ENCODE_LOW"] == 4 and ops["DECODE_LOW"] == 0  # host.lo holds the same records
            else:
                assert set(answers) <= {NOT_ALLOWED} and len(in_low) == 4, (answers, in_low)
                assert _moved(native) == {(0, 1, "ALGORITHM"): 4}
            print(f"\n[{drive.name}] {key}: gpu.lo -> host.lo {api.transition('gpu.lo', 'host.lo')}; moved {_moved(native)}")
        finally:
            manager.shutdown()


@needs_gpu
def test_hints_page_information_and_the_exact_pressure_event():
    """Four levels on the DSA manager. A priority hint on a block's pages (main's retention on pages that exist)
    changes what memory pressure takes first; the eviction queue of a level is visible; and a method that
    listens gets the EXACT pressure event after a step: pages by (from, to, layer group) under cause PRESSURE,
    with what its own transfers moved left out."""
    manager = _dsa_manager(
        kv_cache_config=_kv(_level_mix("sd_listens", host_lo_fraction=0.5), max_tokens=1536, host_bytes=96 << 20),
        cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
        max_batch_size=4,
    )
    try:
        native = manager.impl
        policy = manager._level_mix_mover.policy
        api = _api(manager)
        blocks = 8
        first = _request(1, _prompt(1, blocks, BLOCK))
        _prefill_chunk(manager, first, first.prompt_len)
        _finish_context_step(manager, [first])
        assert api.transfer({first: [2, 3, 4, 5]}, "gpu.lo") == {1: [MOVED] * 4}
        # Hints: priority 0..100, the lowest leaves a level first; the page information shows it.
        assert api.blocks(first).priority.tolist()[:blocks] == [35] * blocks
        assert api.set_retention(first, [0, 1], 90) == 2 and api.set_retention(first, [6], 5) == 1
        assert api.blocks(first).priority.tolist()[:blocks] == [90, 90, 35, 35, 35, 35, 5, 35]
        manager.suspend_request(first)
        queue = api.queued_pages("gpu.hi")
        assert queue.missing == () and queue.queued.all() and len(queue) >= 4
        # The queue is in the order pressure takes the pages: lowest priority first.
        assert queue.priority.tolist()[0] == 5 and sorted(queue.priority.tolist()) == queue.priority.tolist()
        assert api.set_retention(first, [0, 1, 6], 35) == 3  # back to the default for what follows
        assert not policy.events
        # Memory pressure on gpu.hi: other prompts take its pages. The suspended request's level-0 pages go to
        # host.hi (lossless), its low pages to host.lo when gpu.lo fills; none changes precision.
        capacity = manager._level_mix_capacity
        fillers = 2 * (capacity.level0_blocks + capacity.level1_blocks) // 12 + 4
        for index in range(fillers):
            request_id = 100 + index
            filler = _request(request_id, _prompt(request_id, 12, BLOCK))
            _prefill_chunk(manager, filler, filler.prompt_len)
            _finish_context_step(manager, [filler])  # the step end polls the counters and tells the listener
            assert api.transfer({filler: list(range(2, 10))}, "gpu.lo")[request_id].count(MOVED) >= 1
            manager.free_resources(filler)
        probe = _request(999, _prompt(999, 2, BLOCK))
        _prefill_chunk(manager, probe, probe.prompt_len)
        _finish_context_step(manager, [probe])
        manager.free_resources(probe)
        assert policy.events and all(event.exact for event in policy.events)
        told = {}
        for event in policy.events:
            for (src, dst, _), count in event.moved.items():
                told[(src, dst)] = told.get((src, dst), 0) + count
            assert not hasattr(event, "return_fallback")  # nothing falls back, so there is nothing to report
        counted = {key[:2]: count for key, count in _moved(native).items() if key[2] == "PRESSURE"}
        names = api.level_names
        assert set(told) <= {("gpu.hi", "host.hi"), ("gpu.lo", "host.lo")}, told
        assert told.get(("gpu.hi", "host.hi"), 0) > 0 and told.get(("gpu.lo", "host.lo"), 0) > 0, told
        # What the listener was told is what the native counters hold under cause PRESSURE up to its last event.
        for (src, dst), count in told.items():
            assert count <= counted[(names.index(src), names.index(dst))]
        assert not [key for key in _moved(native) if key[2] == "PRESSURE" and key[:2] not in ((0, 2), (1, 3))]
        # The prompt is used again: its high pages return unpacked into gpu.hi, its low pages by plain copies
        # into gpu.lo; nothing is decoded.
        manager.free_resources(first)
        again = _request(2, _prompt(1, blocks, BLOCK) + [5, 6, 7])
        _prefill_chunk(manager, again, again.prompt_len)
        assert api.blocks(again).level.tolist()[:blocks] == [0, 0, 1, 1, 1, 1, 0, 0]
        returned = {key[:2]: count for key, count in _moved(native).items() if key[2] == "RETURN"}
        assert returned == {(2, 0): 4, (3, 1): 4}, returned
        manager.free_resources(again)
        ops = manager._level_mix_mover.state()["migration_op_pages"]
        assert ops["DECODE_LOW"] == 0
        print(f"\nexact pressure events: {len(policy.events)}; told {told}; native by cause {_moved(native)}")
    finally:
        manager.shutdown()


@needs_gpu
@families
def test_prefetch_follows_the_defined_cells(family):
    """gpu.hi + gpu.lo, three blocks of a prompt in gpu.lo. Main's prefetch through the level API takes a cell
    only when the matrix defines it. A method that defines only gpu.hi -> gpu.lo: a prefetch to gpu.hi (of the
    suspended request, then of the prompt's pages in the reuse tree) leaves the low pages in gpu.lo, nothing is
    decoded and no page is counted from gpu.lo to gpu.hi. A method that DEFINES gpu.lo -> gpu.hi: the prefetch
    brings them up, each decoded once."""
    drive = FAMILIES[family]
    blocks = 6
    seen = {}
    for key in ("sd_declares", "sd_moves_up"):
        level_mix_switch.apply_level_mix_config(None, reset=True)
        manager = drive.manager(_level_mix(key))
        try:
            native = manager.impl
            api = _api(manager)
            group = api.default_layer_group()
            request = drive.request(1, _prompt(1, blocks, drive.block, extra=5))
            drive.prefill(manager, request)
            drive.commit(manager, request)
            assert api.transfer({request: [1, 2, 3]}, "gpu.lo") == {1: [MOVED] * 3}
            manager.suspend_request(request)
            suspended_answer = api.prefetch(request, "gpu.hi")
            suspended = api.blocks(request).level.tolist()[:blocks]
            manager.free_resources(request)  # its pages stay in the reuse tree
            scope, tokens = ReuseScope(lora_id=None), list(request.get_tokens(0))[: blocks * drive.block]
            before = api.reuse_blocks(scope, tokens, group).level.tolist()[:blocks]
            tree_answer = api.prefetch_reuse(scope, tokens, "gpu.hi")
            after = api.reuse_blocks(scope, tokens, group).level.tolist()[:blocks]
            ops = manager._level_mix_mover.state()["migration_op_pages"]
            seen[key] = dict(
                suspended_answer=suspended_answer,
                suspended=suspended,
                before=before,
                tree_answer=tree_answer,
                after=after,
                moved=_moved(native),
                decoded=ops["DECODE_LOW"],
            )
        finally:
            manager.shutdown()
    print(f"\n[{drive.name}] prefetch to gpu.hi: {seen}")
    plain, up = seen["sd_declares"], seen["sd_moves_up"]
    assert plain["suspended"] == [0, 1, 1, 1, 0, 0] and plain["after"] == [0, 1, 1, 1, 0, 0], seen
    assert plain["moved"] == {(0, 1, "ALGORITHM"): 3} and plain["decoded"] == 0, seen
    assert up["after"] == [0] * blocks and up["decoded"] == 3, seen
    assert sum(pages for (src, dst, _), pages in up["moved"].items() if (src, dst) == (1, 0)) == 3, seen

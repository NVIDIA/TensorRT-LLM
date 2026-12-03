# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The general level framework on real KV cache managers: the transition matrix of every behaviour, the level
API (page information and the one operation ``transfer``), and the decision points of the policy base class.

Real managers of the DSA family (GLM-5.2-like), DeepSeek-V4, a hybrid recurrent family and RocketKV; no model.
The pure parts: ``kv_cache_manager_v2_tests/test_level_mix_matrix.py`` (the matrix) and
``_torch/kv_cache_compression/test_level_policy_first_last_n.py`` (the base class and the policies on a fake API).
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_level_mix_capacity import (
    BLOCK,
    _dsa_manager,
    _finish_context_step,
    _generation_batch,
    _in_use,
    _Pages,
    _prefill_chunk,
    _request,
    _start_generation,
)
from test_level_mix_config import _dsv4_manager, _first_last_n, _kv

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.kv_cache_compression import level_mix_record_codec as codec
from tensorrt_llm._torch.kv_cache_compression import level_policy
from tensorrt_llm._torch.kv_cache_compression.level_policy import (
    FirstLastNPolicy,
    KvLevelPolicy,
    LeastRecentlySelectedPolicy,
    ManagerLevelApi,
    PageStatus,
    TransferResult,
    register_level_policy,
    unregister_level_policy,
)
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_api, level_mix_matrix, level_mix_switch
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._utils import is_sm_100f
from tensorrt_llm.llmapi.llm_args import FirstLastNLevelPolicyConfig, KvCacheConfig, NoLevelPolicyConfig
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(), reason="a CUDA GPU of the SM100 family is required"
)
ENV = level_mix_switch.LEVEL_MIX_ENV
MOVED, ALREADY_THERE = TransferResult.MOVED, TransferResult.ALREADY_THERE
BUSY, NO_SPACE = TransferResult.BUSY, TransferResult.NO_SPACE
NOT_ALLOWED, NO_PAGE = TransferResult.NOT_ALLOWED, TransferResult.NO_PAGE
FIRST_N = LAST_N = 64


@pytest.fixture(autouse=True)
def clean_switch(monkeypatch):
    """Every test starts without the variable and gives back what a configuration exported."""
    for name in (ENV, wiring.LOW_FRACTION_ENV, wiring.TRACE_ENV, wiring.SHORT_SEQ_MHA_ENV, wiring.CHECK_ENV):
        monkeypatch.delenv(name, raising=False)
    level_mix_switch.apply_level_mix_config(None, reset=True)
    yield
    level_mix_switch.apply_level_mix_config(None, reset=True)


def _two_levels():
    """first_last_n without a host cache: gpu.hi and gpu.lo only."""
    policy = {"name": "first_last_n", "first_n": FIRST_N, "last_n": LAST_N}
    return {"mode": "first_last_n", "gpu_lo_fraction": 0.5, "policy": policy}


def _lrs(**fields):
    policy = {"name": "least_recently_selected", "hot_fraction": 0.0, "period": 2, "max_blocks_per_round": 4}
    return {"mode": "policy", "gpu_lo_fraction": 0.5, "policy": policy, **fields}


def _successors(manager):
    native = manager.impl
    result = []
    for level in range(len(native.cache_tier_list)):
        successor = native.eviction_successor(CacheLevel(level))
        result.append(None if successor is None else int(successor))
    return result


# ---- every behaviour is a level list + the generated matrix + a policy class ---------------------------------------

# Rows = from, columns = to. P memory pressure, A an algorithm, B both, R a request's return, - not defined.
# The base default (pressure to the next deeper level of the page's own precision, the return to the level of
# its own precision a request reads it in) plus the cells the method defines.
TRADITIONAL = [[".", "P pack"], ["R unpack", "."]]
# cold page offloading defines: gpu.hi -> host.lo pressure, quantize; host.lo -> gpu.hi return, decode
COLD_PAGE = [[".", "P enc"], ["R dec", "."]]
# cold page without re-quantization defines ONE cell: gpu.hi -> gpu.lo pressure, quantize (SCOPE item 25: no cell
# from a low level into gpu.hi)
NO_REQUANT = [[".", "P enc", "-"], ["-", ".", "P copy"], ["-", "R copy", "."]]
# mixed precision / hot-cold define: gpu.hi -> gpu.lo algorithm, quantize. Nothing brings a low page back up.
TWO_LEVELS = [[".", "A enc"], ["-", "."]]
# a host that holds low precision only (SCOPE item 26): the pages the method keeps high are quantized when memory
# pressure takes them (gpu.hi -> gpu.lo, BOTH next to the algorithm's cell); low pages go gpu.lo -> host.lo and
# return into gpu.lo; nothing returns to gpu.hi
LOW_HOST = [[".", "B enc", "-"], ["-", ".", "P copy"], ["-", "R copy", "."]]
# DeepSeek-V4, cold page without re-quantization: host.lo -> gpu.hi for the layer groups not read in gpu.lo
NO_REQUANT_WINDOWS = [[".", "P enc", "-"], ["-", ".", "P copy"], ["R dec", "R copy", "."]]
FOUR_LEVELS = [
    [".", "A enc", "P pack", "-"],
    ["-", ".", "-", "P copy"],
    ["R unpack", "-", ".", "-"],
    ["-", "R copy", "-", "."],
]


@needs_gpu
@pytest.mark.parametrize(
    "level_mix, host_bytes, names, table, successors, policy_class",
    [
        (None, 64 << 20, ("gpu.hi", "host.hi"), TRADITIONAL, [1, None], None),
        ({"mode": "offload"}, 64 << 20, ("gpu.hi", "host.hi"), TRADITIONAL, [1, None], None),
        ({"mode": "cold_page"}, 64 << 20, ("gpu.hi", "host.lo"), COLD_PAGE, [1, None], KvLevelPolicy),
        (
            {"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.4},
            64 << 20,
            ("gpu.hi", "gpu.lo", "host.lo"),
            NO_REQUANT,
            [1, 2, None],
            KvLevelPolicy,
        ),
        # Mixed precision. Two levels: nothing below, both levels end their chain. With a host that holds low
        # precision only, what memory pressure takes out of gpu.hi is quantized into gpu.lo (SCOPE item 26).
        (_two_levels(), 0, ("gpu.hi", "gpu.lo"), TWO_LEVELS, [None, None], FirstLastNPolicy),
        (_first_last_n(), 64 << 20, ("gpu.hi", "gpu.lo", "host.lo"), LOW_HOST, [1, 2, None], FirstLastNPolicy),
        (
            _first_last_n(host=0.5),
            64 << 20,
            ("gpu.hi", "gpu.lo", "host.hi", "host.lo"),
            FOUR_LEVELS,
            [2, 3, None, None],
            FirstLastNPolicy,
        ),
        # The hot / cold method: the same level lists and matrices, another policy class.
        (_lrs(), 0, ("gpu.hi", "gpu.lo"), TWO_LEVELS, [None, None], LeastRecentlySelectedPolicy),
        (
            _lrs(host_lo_fraction=0.5),
            64 << 20,
            ("gpu.hi", "gpu.lo", "host.hi", "host.lo"),
            FOUR_LEVELS,
            [2, 3, None, None],
            LeastRecentlySelectedPolicy,
        ),
    ],
    ids=[
        "traditional",
        "offload",
        "cold_page",
        "no_requant_cold_page",
        "first_last_n_two_levels",
        "first_last_n_low_host",
        "first_last_n_four_levels",
        "hot_cold_two_levels",
        "hot_cold_four_levels",
    ],
)
def test_each_behaviour_is_a_level_list_a_matrix_and_a_policy_class(
    level_mix, host_bytes, names, table, successors, policy_class
):
    provider = codec.LevelMixRecordCodecProvider() if level_mix and level_mix["mode"] != "offload" else None
    manager = _dsa_manager(kv_cache_config=_kv(level_mix, host_bytes=host_bytes), cold_page_codec_provider=provider)
    try:
        api = ManagerLevelApi(manager)  # exists on every manager, also with nothing configured
        matrix = level_mix_api.manager_matrix(manager)
        assert matrix is api.matrix and matrix.names == names and matrix.rows() == table, "\n" + matrix.table()
        # The native manager does what the matrix says: the conversion of every pair, the pressure successor of
        # every level, the level that is read in place.
        assert level_mix_matrix.native_differences(matrix, manager.impl) == []
        if manager.impl.has_level_table:
            # A level-mix manager was handed the matrix: the native kinds are the plan's, cell by cell.
            assert level_mix_matrix.native_differences(matrix, manager.impl, kinds=True) == []
        assert _successors(manager) == successors == list(matrix.successors())
        assert [info.name for info in api.levels()] == list(names)
        for src in names:
            for dst in names:
                if src != dst:
                    kind, op = api.transition(src, dst)
                    assert kind == matrix.kind(src, dst).value
                    assert api.transfer_allowed(src, dst) == (kind in ("algorithm", "both"))
        hooks = manager._level_hooks
        if policy_class is None:
            # Nothing configured: main's manager, no level-mix runtime, no policy; the API is there all the same.
            assert manager._level_mix_mover is None and not manager.impl.has_level_table
            assert hooks is None or not hooks.policies
        else:
            assert type(hooks.policy) is policy_class
            assert (manager._level_mix_mover.policy is None) == (policy_class is KvLevelPolicy)
            # The start-up record (and with a trace prefix <prefix>.rank<r>.rules.json) carries the matrix.
            record = manager._level_mix_rules["transition_matrix"]
            assert record["table"] == table and [level["name"] for level in record["levels"]] == list(names)
            assert record["policy_classes"] == [policy_class.__name__]
            assert record["entries"]["gpu.hi->" + names[1]]["kind"] == matrix.kind(0, 1).value
            assert "transfer" in record["native_backing"] and record["undelivered_decision_points"]
    finally:
        manager.shutdown()


# ---- rules.transitions: the user overrides an entry ----------------------------------------------------------------


@needs_gpu
def test_rules_transitions_reach_the_manager_and_the_api():
    codec_provider = codec.LevelMixRecordCodecProvider
    # An entry forbidden by the user is forbidden for an algorithm; the rest of the matrix is the generated one.
    rules = {"transitions": {"gpu.hi->host.lo": "forbidden", "gpu.hi->disk.lo": "both"}}
    manager = _dsa_manager(kv_cache_config=_kv(_first_last_n(host=0.5, rules=rules)), cold_page_codec_provider=codec_provider())
    try:
        api = manager._level_mix_mover.policy.kv
        assert api.matrix.rows() == FOUR_LEVELS  # the cell was not defined anyway; the rule is recorded
        assert api.transition("gpu.hi", "host.lo") == ("forbidden", "encode") and not api.transfer_allowed("gpu.hi", "host.lo")
        assert manager._level_mix_rules["transition_matrix"]["overrides"] == [["gpu.hi", "host.lo", "forbidden"]]
        assert level_mix_matrix.native_differences(api.matrix, manager.impl) == []
    finally:
        manager.shutdown()
    level_mix_switch.apply_level_mix_config(None, reset=True)

    # "both" for gpu.hi -> gpu.lo: the user lets memory pressure lower the precision inside the GPU (what the
    # engine did before the matrix): gpu.lo is the pressure successor of gpu.hi again. Since SCOPE items 25 and 26
    # memory pressure into the low GPU level needs no way back to gpu.hi (what was quantized is read in gpu.lo; a
    # page a request still writes is not taken), and with a host that holds low precision only the cell is the
    # layout's own: the rule alone builds, and the user may still write the two decode returns.
    rules = {"transitions": {"gpu.hi->gpu.lo": "both"}}
    manager = _dsa_manager(kv_cache_config=_kv(_first_last_n(rules=rules)), cold_page_codec_provider=codec_provider())
    try:
        api = manager._level_mix_mover.policy.kv
        assert api.matrix.rows() == [[".", "B enc", "-"], ["-", ".", "P copy"], ["-", "R copy", "."]]
        assert _successors(manager) == [1, 2, None]
    finally:
        manager.shutdown()
    level_mix_switch.apply_level_mix_config(None, reset=True)
    rules = {"transitions": {"gpu.hi->gpu.lo": "both", "gpu.lo->gpu.hi": "return", "host.lo->gpu.hi": "return"}}
    manager = _dsa_manager(kv_cache_config=_kv(_first_last_n(rules=rules)), cold_page_codec_provider=codec_provider())
    try:
        api = manager._level_mix_mover.policy.kv
        assert api.matrix.rows() == [[".", "B enc", "-"], ["R dec", ".", "P copy"], ["R dec", "R copy", "."]]  # the user's
        assert _successors(manager) == [1, 2, None] and type(manager._level_hooks.policy) is FirstLastNPolicy
    finally:
        manager.shutdown()
    level_mix_switch.apply_level_mix_config(None, reset=True)

    # Pressure only for gpu.hi -> gpu.lo: no algorithm may take the pair. The base class runs; transfer answers
    # NOT_ALLOWED; a policy that needs the pair does not bind, and says which entry stops it.
    rules = {"transitions": {"gpu.hi->gpu.lo": "pressure"}}
    level_mix = {"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.5, "rules": rules}
    manager = _dsa_manager(kv_cache_config=_kv(level_mix), cold_page_codec_provider=codec_provider())
    try:
        api = ManagerLevelApi(manager)
        assert api.matrix.rows() == NO_REQUANT and _successors(manager) == [1, 2, None]
        request = _request(1, list(range(1000, 1000 + 6 * BLOCK)))
        _prefill_chunk(manager, request, 6 * BLOCK)
        _finish_context_step(manager, [request])
        assert api.transfer({request: [2, 3]}, "gpu.lo") == {1: [NOT_ALLOWED, NOT_ALLOWED]}
        assert api.blocks(request).level.tolist() == [0] * 6 and manager._level_mix_mover.move_calls == 0
        with pytest.raises(ValueError) as error:
            FirstLastNPolicy(FirstLastNLevelPolicyConfig()).bind_kv_cache_managers(manager)
        assert "moves blocks from gpu.hi to gpu.lo, but level_mix does not allow that transfer: the transition matrix has it as 'pressure'" in str(error.value)
        manager.free_resources(request)
    finally:
        manager.shutdown()
    level_mix_switch.apply_level_mix_config(None, reset=True)

    # A low GPU level that no behaviour fills is a start-up error: here the user forbade the policy's own cell.
    with pytest.raises(ValueError, match="no behaviour defines a move into it"):
        _dsa_manager(
            kv_cache_config=_kv(_first_last_n(host=0.5, rules={"transitions": {"gpu.hi->gpu.lo": "forbidden"}})),
            cold_page_codec_provider=codec_provider(),
        )
    level_mix_switch.apply_level_mix_config(None, reset=True)
    # A rule the matrix cannot hold is a start-up error.
    with pytest.raises(ValueError, match="cannot be a pressure entry"):
        _dsa_manager(
            kv_cache_config=_kv(_first_last_n(host=0.5, rules={"transitions": {"host.lo->gpu.lo": "pressure"}})),
            cold_page_codec_provider=codec_provider(),
        )
    level_mix_switch.apply_level_mix_config(None, reset=True)
    # The user may define a cell no behaviour defines, also "a low page back up" (an algorithm then has to ask
    # for it). The matrix has it, the native manager was handed it, and a transfer along it moves the page.
    rules = {"transitions": {"gpu.lo->gpu.hi": "algorithm"}}
    manager = _dsa_manager(kv_cache_config=_kv(_first_last_n(host=0.5, rules=rules)), cold_page_codec_provider=codec_provider())
    try:
        api = manager._level_mix_mover.policy.kv
        assert api.transition("gpu.lo", "gpu.hi") == ("algorithm", "decode") and api.transfer_allowed("gpu.lo", "gpu.hi")
        request = _request(1, list(range(1000, 1000 + 8 * BLOCK)))
        _prefill_chunk(manager, request, 8 * BLOCK)
        _finish_context_step(manager, [request])
        assert api.blocks(request).level.tolist() == [0, 0, 1, 1, 1, 1, 0, 0]
        assert api.transfer({request: [2, 3]}, "gpu.hi") == {1: [MOVED, MOVED]}
        assert api.blocks(request).level.tolist() == [0, 0, 0, 0, 1, 1, 0, 0]
        manager.free_resources(request)
    finally:
        manager.shutdown()
    level_mix_switch.apply_level_mix_config(None, reset=True)
    with pytest.raises(ValueError, match="write it as"):
        _kv(_first_last_n(rules={"transitions": {"gpu.hi=>gpu.lo": "both"}}))


@needs_gpu
def test_a_policy_class_asks_for_matrix_entries():
    """``transition_overrides`` of the policy class the configuration names join the matrix before the manager is
    built; the user's rules win."""

    class Offloader(KvLevelPolicy):
        requires_levels = ("gpu.lo",)
        requires_transfers = (("gpu.hi", "gpu.lo"),)  # the cell it moves pages along: algorithm, quantize
        # One more cell: it may also push low pages to the host itself (pressure uses that cell: both).
        transition_overrides = {("gpu.lo", "host.lo"): "algorithm"}

        def __init__(self, config, *, selection_source=None, **kwargs):
            super().__init__(config, **kwargs)

    register_level_policy("offloader", Offloader)
    try:
        policy = {"name": "registered", "key": "offloader"}
        level_mix = {"mode": "policy", "gpu_lo_fraction": 0.5, "host_lo_fraction": 0.5, "policy": policy}
        manager = _dsa_manager(kv_cache_config=_kv(level_mix), cold_page_codec_provider=codec.LevelMixRecordCodecProvider())
        try:
            api = manager._level_mix_mover.policy.kv
            assert api.matrix.rows()[:2] == [[".", "A enc", "P pack", "-"], ["-", ".", "-", "B copy"]]
            assert api.transfer_allowed("gpu.lo", "host.lo") and not api.transfer_allowed("gpu.hi", "host.lo")
        finally:
            manager.shutdown()
        level_mix_switch.apply_level_mix_config(None, reset=True)
        level_mix["rules"] = {"transitions": {"gpu.hi->host.lo": "algorithm"}}
        manager = _dsa_manager(kv_cache_config=_kv(level_mix), cold_page_codec_provider=codec.LevelMixRecordCodecProvider())
        try:
            assert manager._level_mix_mover.policy.kv.matrix.rows()[0] == [".", "A enc", "P pack", "A enc"]
        finally:
            manager.shutdown()
    finally:
        unregister_level_policy("offloader")


# ---- page information through the one LevelApi --------------------------------------------------------------------


@needs_gpu
def test_page_information_of_levels_layer_groups_and_blocks():
    manager = _dsa_manager(
        kv_cache_config=_kv(_first_last_n(host=0.5)),
        cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
        max_batch_size=4,
    )
    try:
        mover = manager._level_mix_mover
        api = mover.policy.kv
        assert isinstance(api, ManagerLevelApi) and api.tokens_per_block == BLOCK and api.rewind_tail_tokens == 0
        # Levels: what each is, and per pool group the slots.
        levels = api.levels()
        assert [(l.name, l.hardware, l.precision, l.is_device, l.read_in_place) for l in levels] == [
            ("gpu.hi", "gpu", "hi", True, False),
            ("gpu.lo", "gpu", "lo", True, True),
            ("host.hi", "host", "hi", False, False),
            ("host.lo", "host", "lo", False, False),
        ]
        for info in levels:
            (pool_group,) = info.pool_groups  # one layer group, one pool group in every level
            assert pool_group.layer_groups == (0,) and pool_group.slots > 0
            assert 0 <= pool_group.slots - pool_group.free <= 1  # level 0 may hold the manager's guard page
            assert info.quota_bytes == pool_group.slots * pool_group.page_bytes
            assert info.free_bytes == pool_group.free * pool_group.page_bytes and info.used_fraction < 0.05
        assert levels[1].pool_groups[0].page_bytes < levels[0].pool_groups[0].page_bytes  # records are smaller
        # Layer groups: the level rules of each, derived from the matrix.
        (group,) = api.layer_groups()
        assert group.kind in ("full history", "sparse") and group.holds == (True, True, True, True)
        assert group.read_levels == ("gpu.hi", "gpu.lo") and group.codec_keeps_bytes is False
        assert group.pressure_target == {"gpu.hi": "host.hi", "gpu.lo": "host.lo", "host.hi": None, "host.lo": None}
        assert group.return_level == {"gpu.lo": "gpu.lo", "host.hi": "gpu.hi", "host.lo": "gpu.lo"}

        pages = _Pages(manager, 20261231)
        request = _request(1, list(range(1000, 1000 + 20 * BLOCK)))
        _prefill_chunk(manager, request, 20 * BLOCK)
        pages.write_new_blocks(1)
        info = api.blocks(request)
        assert len(info) == 20 and info.level.tolist() == [0] * 20 and not info.committed.any()
        assert info.locked_by_caller.all() and (info.status == PageStatus.LOCKED.value).all()
        # Every field is answered by the native page information: a locked page is in no eviction queue, and
        # its priority is the default.
        assert info.missing == () and not info.queued.any() and info.priority.tolist() == [35] * 20
        _finish_context_step(manager, [request])
        info = api.blocks(request, sharers=True)
        assert info.level.tolist() == [0] * 2 + [1] * 16 + [0] * 2 and info.committed.all() and info.full.all()
        assert (info.slot >= 0).all() and info.num_lockers.tolist() == [1] * 20
        hot_bytes, low_bytes = (levels[index].pool_groups[0].page_bytes for index in (0, 1))
        assert info.bytes.tolist() == [hot_bytes] * 2 + [low_bytes] * 16 + [hot_bytes] * 2
        assert info.missing == ()
        assert api.levels()[1].used_fraction > 0.0
        # A second request that reuses the prompt reads the same pages: who shares which block.
        second = _request(2, list(range(1000, 1000 + 20 * BLOCK)) + list(range(7000, 7000 + 4 * BLOCK)))
        _prefill_chunk(manager, second, second.prompt_len)
        shared = api.shared_with(second)
        assert shared[:20] == [(1,)] * 20 and shared[20:] == [()] * 4
        assert api.shared_with(request) == [(2,)] * 20
        assert api.blocks(second, sharers=True).num_lockers.tolist() == [2] * 20 + [1] * 4
        # A request that is not running: its pages are visible too, where they are; it has none locked.
        manager.suspend_request(second)
        info = api.blocks(second)
        assert not api.is_running(second) and info.missing == () and not info.locked_by_caller.any()
        assert info.level.tolist() == [0] * 2 + [1] * 16 + [0] * 6
        assert api.shared_with(second) == []
        # The eviction queue of a level, in the order memory pressure takes the pages: here the four pages only
        # the suspended request holds (the others are locked by the first request).
        queued = api.queued_pages("gpu.hi")
        assert queued.missing == () and len(queued) >= 4 and queued.queued.all()
        with pytest.raises(KeyError, match="'tape.hi' is not built"):
            api.queued_pages("tape.hi")
        # Block counters: the sparse selection is there under its name for every policy; others are not.
        assert api.block_counter_names() == ("selected",)
        with pytest.raises(KeyError, match="no block counter 'heat' is registered"):
            api.block_counters(request, "heat")
        backing = api.native_backing()
        general = "native (the general calls of the installed native manager)"
        for served in ("transfer", "transfer_reuse", "transfer_queued", "set_retention", "blocks", "queued_pages"):
            assert backing[served] == general, served
        manager.free_resources(second)
        manager.free_resources(request)
    finally:
        manager.shutdown()


@needs_gpu
def test_layer_groups_of_deepseek_v4_have_their_own_level_rules():
    """One matrix for the manager; per layer group what is derived from it: the compressed history is read in
    gpu.lo and comes back there, the sliding-window caches and the compressor state hold no slots in gpu.lo,
    fall past it to the host and return to gpu.hi, stored as they are."""
    kv_cache_config = KvCacheConfig(
        max_tokens=4096, enable_block_reuse=True, event_buffer_max_size=0, host_cache_size=3 << 30,
        level_mix={"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.3},
    )
    manager = _dsv4_manager(kv_cache_config, codec.LevelMixRecordCodecProvider())
    try:
        api = ManagerLevelApi(manager)
        assert api.matrix.rows() == NO_REQUANT_WINDOWS
        groups = api.layer_groups()
        read = [group for group in groups if "gpu.lo" in group.read_levels]
        other = [group for group in groups if "gpu.lo" not in group.read_levels]
        assert read and other
        for group in read:
            assert group.holds == (True, True, True) and group.codec_keeps_bytes is False
            assert group.pressure_target == {"gpu.hi": "gpu.lo", "gpu.lo": "host.lo", "host.lo": None}
            assert group.return_level == {"gpu.lo": "gpu.lo", "host.lo": "gpu.lo"}
        for group in other:
            assert group.holds == (True, False, True) and group.codec_keeps_bytes is True
            assert group.pressure_target == {"gpu.hi": "host.lo", "host.lo": None}
            assert group.return_level == {"host.lo": "gpu.hi"}
        # Per level and pool group: only the layer groups that hold slots there.
        low = api.levels()[1]
        assert sorted(g for pool in low.pool_groups for g in pool.layer_groups) == sorted(g.index for g in read)
        assert api.default_layer_group() == read[0].index
    finally:
        manager.shutdown()


# ---- the one operation: transfer -----------------------------------------------------------------------------------


# The tests of ``transfer`` on a real manager (exact blocks and one answer per block; a page two running requests
# hold moves once for those that name it) are in test_level_mix_general_transfer.py, written for the general
# native transfer the level API uses (``level_api.USE_NATIVE_GENERAL``): each of the six results, the cause in
# the native counters, a method that defines gpu.lo -> gpu.hi, a method that declares a pressure cell. The two
# tests that stood here pinned the first native version's window moves (one native call per run of blocks) and
# a cell declared AFTER the manager was built, which the native matrix (fixed at construction) cannot take.


@needs_gpu
def test_the_general_native_calls_back_the_same_api(monkeypatch):
    """The switch ``level_api.USE_NATIVE_GENERAL``: the same ``LevelApi``, served by the general native calls
    (``transfer_blocks``, ``get_page_info``, ...) where the installed native manager has them. The policy and
    the callers do not change. Skipped on a native build without them."""
    from tensorrt_llm._torch.kv_cache_compression.level_policy import level_api

    manager = _dsa_manager(
        kv_cache_config=_kv(_first_last_n(host=0.5)),
        cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
        max_batch_size=4,
    )
    try:
        if not hasattr(manager.impl, "transfer_blocks"):
            pytest.skip("the installed native manager has no general transfer yet")
        monkeypatch.setattr(level_api, "USE_NATIVE_GENERAL", True)
        mover = manager._level_mix_mover
        api = mover.policy.kv
        assert api.native_backing()["transfer"].startswith("native (the general calls")
        pages = _Pages(manager, 20261236)
        request = _request(1, list(range(1000, 1000 + 20 * BLOCK)))
        _prefill_chunk(manager, request, 20 * BLOCK)
        pages.write_new_blocks(1)
        _finish_context_step(manager, [request])  # the first-N / last-N policy, through the general transfer
        info = api.blocks(request)
        assert info.level.tolist() == [0] * 2 + [1] * 16 + [0] * 2 and info.missing == ()
        assert info.committed.all() and info.full.all() and info.locked_by_caller.all()
        assert mover.pages_moved == 16 and mover.state()["device_level_moves"] == [16, 0]
        pages.check([1], 20)
        # Exact blocks, one answer each; a cell the matrix does not give to an algorithm stays refused.
        assert api.transfer({1: [18, 2, 25]}, "gpu.lo") == {1: [MOVED, ALREADY_THERE, NO_PAGE]}
        assert api.transfer({1: [2, 3]}, "gpu.hi") == {1: [NOT_ALLOWED, NOT_ALLOWED]}
        # A request that is not running: its pages are visible too.
        manager.suspend_request(request)
        info = api.blocks(request)
        assert (info.level >= 0).all() and not info.locked_by_caller.any() and info.missing == ()
        queued = api.queued_pages("gpu.hi")
        assert queued.missing == () and len(queued) >= 1
        manager.free_resources(request)
    finally:
        manager.shutdown()


# ---- the decision points, delivered by every manager class ---------------------------------------------------------


class Recorder(KvLevelPolicy):
    """Overrides every decision point and writes down the calls."""

    def __init__(self, config, *, selection_source=None, **kwargs):
        super().__init__(config, **kwargs)
        self.calls = []
        self.veto = 0  # answers False to this many admissions

    def on_request_init(self, request, **kwargs):
        self.calls.append(("init", request.py_request_id))

    def on_admission(self, request, info, **kwargs):
        self.calls.append(("admission", request.py_request_id, info.prompt_tokens, dict(info.reused_tokens_by_level), info.vetoes_so_far))
        if self.veto:
            self.veto -= 1
            return False
        return True

    def on_request_resumed(self, request, **kwargs):
        self.calls.append(("resumed", level_policy.request_id_of(request)))

    def on_step_end(self, requests, step=None, **kwargs):
        self.calls.append(("step", step.kind, [request.py_request_id for request in requests]))
        super().on_step_end(requests, step)

    def on_blocks_committed(self, request, first_block, last_block, **kwargs):
        self.calls.append(("committed", request.py_request_id, first_block, last_block))

    def on_generation_step_end(self, scheduled_batch, **kwargs):
        self.calls.append(("generation", [r.py_request_id for r in scheduled_batch.generation_requests]))

    def on_level_pressure(self, event, **kwargs):
        self.calls.append(("pressure", dict(event.moved), dict(event.dropped), dict(event.returned), event.exact))

    def on_request_suspended(self, request, **kwargs):
        self.calls.append(("suspended", level_policy.request_id_of(request)))

    def on_locks_released(self, request_id=None, reason="", **kwargs):
        self.calls.append(("released", request_id, reason))

    def on_request_finish(self, request, **kwargs):
        self.calls.append(("finish", level_policy.request_id_of(request)))
        super().on_request_finish(request)

    def take(self):
        calls, self.calls = self.calls, []
        return calls


def _drive_one_request(manager, policy, blocks=6):
    """Admission, a prefill chunk, two generation steps, suspend, resume, close: every decision point once."""
    request = _request(1, list(range(1000, 1000 + blocks * BLOCK)), max_new_tokens=16)
    policy.veto = 2
    # The engine's own admission passed twice and the policy said "not in this pass"; nothing was resumed.
    assert manager.prepare_context_cache(request) is None and manager.prepare_context_cache(request) is None
    assert not manager.kv_cache_map[1].is_active
    vetoed = policy.take()
    assert vetoed == [("init", 1), ("admission", 1, blocks * BLOCK, {}, 0), ("admission", 1, blocks * BLOCK, {}, 1)]
    _prefill_chunk(manager, request, blocks * BLOCK)
    assert policy.take() == [("admission", 1, blocks * BLOCK, {}, 2), ("resumed", 1)]
    _finish_context_step(manager, [request])
    assert policy.take() == [("step", "context", [1]), ("committed", 1, 0, blocks - 1)]
    _start_generation(request)
    assert manager.try_allocate_generation(request)
    for _ in range(2):
        assert manager.try_allocate_generation(request)
        request.add_new_token(9, 0)
        manager.update_resources(_generation_batch([request]), SimpleNamespace())
    assert policy.take() == [("step", "generation", [1]), ("generation", [1])] * 2
    manager.suspend_request(request)
    assert policy.take() == [("suspended", 1), ("released", 1, "suspended")]
    assert manager.try_allocate_generation(request)
    assert policy.take() == [("resumed", 1)]
    manager.free_resources(request)
    assert policy.take() == [("finish", 1), ("released", 1, "closed")]
    # A request that is closed while it is suspended held no lock.
    other = _request(2, list(range(5000, 5000 + 2 * BLOCK)))
    _prefill_chunk(manager, other, 2 * BLOCK)
    _finish_context_step(manager, [other])
    manager.suspend_request(other)
    manager.free_resources(other)
    assert [call[0] for call in policy.take()] == ["init", "admission", "resumed", "step", "committed", "suspended", "released", "finish"]


@needs_gpu
@pytest.mark.parametrize(
    "level_mix",
    [
        None,  # the traditional manager: gpu.hi, host.hi; no level-mix runtime at all
        {"mode": "cold_page"},
        {"mode": "policy", "gpu_lo_fraction": 0.5, "policy": {"name": "registered", "key": "recorder"}},
    ],
    ids=["traditional", "cold_page", "policy"],
)
def test_decision_points_are_delivered(level_mix):
    class PolicyModeRecorder(Recorder):
        """Named by the configuration of a manager with a low GPU level: a policy defines the cell it fills."""

        requires_levels = ("gpu.lo",)
        requires_transfers = (("gpu.hi", "gpu.lo"),)

    """The same policy class on the traditional manager (bound the compression-manager way), on a manager
    whose low-precision levels are below the GPU, and named by the configuration of a manager with a low GPU
    level: every decision point is delivered, in order, with the request."""
    register_level_policy("recorder", PolicyModeRecorder)
    try:
        provider = codec.LevelMixRecordCodecProvider() if level_mix else None
        manager = _dsa_manager(kv_cache_config=_kv(level_mix), cold_page_codec_provider=provider)
        try:
            if level_mix and level_mix["mode"] == "policy":
                policy = manager._level_mix_mover.policy
                assert type(policy) is PolicyModeRecorder and manager._level_hooks.policies == [policy]
            else:
                policy = Recorder(NoLevelPolicyConfig())
                policy.bind_kv_cache_managers(manager)
                assert manager._level_hooks.policies == [policy] and policy.kv_cache_manager is manager
                assert isinstance(policy.kv, ManagerLevelApi)
            _drive_one_request(manager, policy)
            assert not manager._level_hooks._requests and not manager._level_hooks._vetoes
        finally:
            manager.shutdown()
    finally:
        unregister_level_policy("recorder")


@needs_gpu
def test_on_level_pressure_reports_what_pressure_did_after_the_step():
    """Memory pressure is the engine's: it is not a decision point. A policy that listens is told after the step
    what moved, from which level to which (from the native counters by source, destination, layer group and
    cause: exact)."""
    manager = _dsa_manager(
        kv_cache_config=_kv({"mode": "cold_page"}, max_tokens=1536),
        cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
    )
    try:
        policy = Recorder(NoLevelPolicyConfig())
        policy.bind_kv_cache_managers(manager)
        level0 = sum(int(group.total) for group in manager.impl.get_storage_statistics(CacheLevel(0)))
        for index in range(2 * level0 // 12 + 2):
            filler = _request(100 + index, [100000 * (100 + index) + token for token in range(12 * BLOCK)])
            _prefill_chunk(manager, filler, 12 * BLOCK)
            _finish_context_step(manager, [filler])
            manager.free_resources(filler)
        events = [call for call in policy.take() if call[0] == "pressure"]
        assert events, "the fillers pushed pages out of level 0 and no event was delivered"
        moved = sum(pages_moved for _, by_pair, _, _, _ in events for pages_moved in by_pair.values())
        pairs = {pair[:2] for _, by_pair, _, _, _ in events for pair in by_pair}
        assert pairs == {("gpu.hi", "host.lo")} and moved > 0 and all(exact for *_, exact in events)
        stats = manager.impl.get_storage_statistics(CacheLevel(0))
        assert moved <= sum(int(group.evicted_blocks) for group in stats)
    finally:
        manager.shutdown()


@needs_gpu
def test_a_policy_that_needs_a_low_gpu_level_does_not_bind_to_the_traditional_manager():
    manager = _dsa_manager(kv_cache_config=_kv(None))
    try:
        with pytest.raises(ValueError, match=r"needs level\(s\) \['gpu.lo'\], but level_mix built \['gpu.hi', 'host.hi'\]"):
            FirstLastNPolicy(FirstLastNLevelPolicyConfig()).bind_kv_cache_managers(manager)
        assert manager._level_hooks is None or not manager._level_hooks.policies
        # The base class binds to it (it requires nothing) and changes nothing.
        policy = KvLevelPolicy(NoLevelPolicyConfig())
        policy.bind_kv_cache_managers(manager)
        request = _request(1, list(range(1000, 1000 + 6 * BLOCK)))
        _prefill_chunk(manager, request, 6 * BLOCK)
        _finish_context_step(manager, [request])
        assert policy.kv.blocks(request).level.tolist() == [0] * 6 and policy.kv.native_move_calls == 0
        manager.free_resources(request)
    finally:
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("family", ["hybrid_qwen35", "hybrid_nemotron"])
def test_the_hybrid_managers_own_context_update_reaches_the_step_hook(family):
    """The hybrid recurrent managers replace ``update_context_resources`` with a loop of their own; it delivers
    the step's decision points like the base class's (and the level-mix runtime records the levels)."""
    import test_level_mix_families as families

    manager = families._build(family, {"mode": "cold_page", "low_format": "raw"})
    try:
        hooks = manager._level_hooks
        assert type(hooks.policy) is KvLevelPolicy  # level-mix without a policy drives the base class
        mover = manager._level_mix_mover
        steps = (hooks.steps, None if mover is None else mover.steps)
        policy = Recorder(NoLevelPolicyConfig())
        policy.bind_kv_cache_managers(manager)
        assert hooks.policies == [policy]
        request = families._request(1, list(range(100, 100 + 4 * families.BLOCK)))
        families._prefill(manager, request)
        request.move_to_next_context_chunk()
        manager.update_context_resources(SimpleNamespace(context_requests=[request], generation_requests=[]))
        calls = policy.take()
        assert ("step", "context", [1]) in calls and calls[0] == ("init", 1), calls
        assert hooks.steps == steps[0] + 1 and (mover is None or mover.steps == steps[1] + 1)
        manager.free_resources(request)
        assert ("finish", 1) in policy.take()
    finally:
        manager.shutdown()


@needs_gpu
def test_rocketkv_update_reaches_the_step_hook():
    """RocketKV replaces ``update_resources`` without calling the base class; it delivers the step's decision
    points too. (RocketKV has no low-precision format: it runs the traditional levels.)"""
    import test_level_mix_families as families

    manager = families._build("rocketkv", None)
    try:
        assert manager._level_hooks is None and manager._level_mix_mover is None
        policy = Recorder(NoLevelPolicyConfig())
        policy.bind_kv_cache_managers(manager)
        batch = SimpleNamespace(context_requests=[], generation_requests=[])
        manager.update_resources(batch, SimpleNamespace())
        assert policy.take() == [("step", "generation", []), ("generation", [])]
        manager.update_context_resources(batch)
        assert policy.take() == [("step", "context", [])]
    finally:
        manager.shutdown()


# ---- a worked example: a policy from outside that decides from page information ------------------------------------


class ColdestBlocksPolicy(KvLevelPolicy):
    """Keep the ``keep_hot`` most selected full blocks of every request in gpu.hi and demote the others;
    promote a block again when it is among the most selected again, where the matrix lets an algorithm."""

    requires_levels = ("gpu.lo",)
    requires_transfers = (("gpu.hi", "gpu.lo"),)
    uses_block_counters = ("selected",)

    def __init__(self, config, *, selection_source=None, **kwargs):
        super().__init__(config, **kwargs)
        self.keep_hot = int(config.params.get("keep_hot", 4))
        self.demoted = self.promoted = 0

    def on_step_end(self, requests, step=None, **kwargs):
        for request in requests:
            info = self.kv.blocks(request)
            heat = self.kv.block_counters(request, "selected")
            movable = np.flatnonzero(info.full)
            order = movable[np.argsort(heat[movable], kind="stable")]  # coldest first
            split = max(0, order.size - self.keep_hot)
            down = sorted(int(block) for block in order[:split] if info.level[block] == 0)
            if down:
                answers = self.kv.transfer({request.py_request_id: down}, "gpu.lo")[request.py_request_id]
                self.demoted += answers.count(MOVED)
            up = sorted(int(block) for block in order[split:] if info.level[block] == 1)
            if up and self.kv.transfer_allowed("gpu.lo", "gpu.hi"):
                answers = self.kv.transfer({request.py_request_id: up}, "gpu.hi")[request.py_request_id]
                self.promoted += answers.count(MOVED)


class _ScriptedCounts:
    """A block-counter source a test fills: request id -> counts since the last read."""

    def __init__(self):
        self.pending = {}

    def counts(self, scheduled_batch):
        pending, self.pending = self.pending, {}
        return pending


@needs_gpu
def test_an_example_policy_registered_from_outside_runs_on_a_real_manager():
    """What the compression layer does: one class, one ``register_level_policy``, and the configuration names
    it. Nothing of the manager or the policy package is edited. The policy decides from page information
    (where each block is, how often it was selected) and moves with ``transfer``."""
    register_level_policy("coldest_blocks", ColdestBlocksPolicy)
    try:
        policy_config = {"name": "registered", "key": "coldest_blocks", "params": {"keep_hot": 4}}
        manager = _dsa_manager(
            kv_cache_config=_kv({"mode": "policy", "gpu_lo_fraction": 0.5, "policy": policy_config}, host_bytes=0),
            cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
        )
        try:
            mover = manager._level_mix_mover
            policy = mover.policy
            assert type(policy) is ColdestBlocksPolicy and manager._level_hooks.policies == [policy]
            # The counter "selected" is the reader's own selection count; the test scripts it.
            hooks = manager._level_hooks
            assert hooks.block_counter_names() == ("selected",) and mover._selection_source is not None
            source = hooks._sources["selected"] = _ScriptedCounts()
            pages = _Pages(manager, 20261234)
            request = _request(1, list(range(1000, 1000 + 10 * BLOCK)))
            _prefill_chunk(manager, request, 10 * BLOCK)
            pages.write_new_blocks(1)
            source.pending = {1: np.asarray([1, 0, 2, 50, 3, 60, 4, 70, 5, 80])}
            _finish_context_step(manager, [request])
            api = policy.kv
            assert api.blocks(request).level.tolist() == [1, 1, 1, 0, 1, 0, 1, 0, 1, 0] and policy.demoted == 6
            assert api.block_counters(request, "selected").tolist() == [1, 0, 2, 50, 3, 60, 4, 70, 5, 80]
            pages.check([1], 10)
            # Block 0 becomes the most selected, block 3 the least of the hot ones: 3 is demoted. Promoting 0
            # is the cell gpu.lo -> gpu.hi, which no behaviour defined here, so the policy does not ask. (A
            # method that wants it declares it; then it is supported once the native transfer serves it.)
            _start_generation(request)
            assert manager.try_allocate_generation(request)
            assert manager.try_allocate_generation(request)
            request.add_new_token(9, 0)
            source.pending = {1: np.asarray([500, 0, 0, 0, 0, 100, 0, 100, 0, 100])}
            manager.update_resources(_generation_batch([request]), SimpleNamespace())
            assert api.blocks(request).level.tolist()[:10] == [1, 1, 1, 1, 1, 0, 1, 0, 1, 0]
            assert policy.demoted == 7 and policy.promoted == 0 and not api.transfer_allowed("gpu.lo", "gpu.hi")
            assert api.transition("gpu.lo", "gpu.hi") == ("forbidden", "decode")  # not defined by any behaviour
            assert api.block_counters(request, "selected")[:10].tolist() == [501, 0, 2, 50, 3, 160, 4, 170, 5, 180]
            state = mover.state()
            assert state["policy"] == "registered" and state["pages_moved"] == 7
            pages.check([1], 10)
            manager.free_resources(request)
            assert not hooks._totals["selected"]
        finally:
            manager.shutdown()
    finally:
        unregister_level_policy("coldest_blocks")

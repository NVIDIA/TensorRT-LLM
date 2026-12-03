# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The extension point of the cache levels: main's hooks of ``KVCacheCompressionManager`` for a future level method.

A test-local method defines a cell with ``level_transition_cells`` and moves pages along it, sets the split of its
levels with ``level_shares``, and calls ``ManagerLevelApi.transfer`` over the general native transfer on
``DSACacheManagerV2`` and ``DeepseekV4CacheManager``: every result, and the cause in the native counters."""

from typing import Literal

import pytest
from cache_levels_helpers import (
    BLOCK,
    TOKENS,
    _built_by_hand,
    _dsa_manager,
    _dsv4_builder,
    _dsv4_finish_context_step,
    _dsv4_prefill,
    _dsv4_request,
    _finish_context_step,
    _levels_of,
    _Pages,
    _prefill_chunk,
    _prefill_pass,
    _request,
    clean_level_state,  # noqa: F401  (autouse)
    needs_gpu,
)
from cache_levels_helpers import _method_kv as _kv
from pydantic import Field

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.pyexecutor.kv_cache.levels import switch as cache_levels_switch
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods import KvLevelPolicy, TransferResult
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods.layout import KvLevelMethodConfig
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import records as codec
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.transfer import GPU_HI, GPU_LO, request_id_of
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel
from tensorrt_llm.runtime.kv_cache_manager_v2 import TransferResult as NativeResult

MOVED, ALREADY_THERE = TransferResult.MOVED, TransferResult.ALREADY_THERE
BUSY, NOT_ALLOWED, NO_PAGE = TransferResult.BUSY, TransferResult.NOT_ALLOWED, TransferResult.NO_PAGE


class _DeclaresConfig(KvLevelMethodConfig):
    algorithm: Literal["test_declares"] = Field(default="test_declares")


class Declares(KvLevelPolicy):
    """Defines gpu.hi -> gpu.lo (algorithm, quantize) and decides nothing."""

    requires_transfers = (("gpu.hi", "gpu.lo"),)

    def __init__(self):
        super().__init__(_DeclaresConfig())


FAMILIES = {
    # name: (builder, block tokens, max_tokens, request, prefill, commit)
    "dsa": (
        _dsa_manager,
        BLOCK,
        1536,
        _request,
        lambda manager, request: _prefill_chunk(manager, request, request.prompt_len),
        lambda manager, request: _finish_context_step(manager, [request]),
    ),
    "dsv4": (
        _dsv4_builder,
        TOKENS,
        8192,
        _dsv4_request,
        _dsv4_prefill,
        lambda manager, request: _dsv4_finish_context_step(manager, request, request.prompt_len),
    ),
}


def _moved(native):
    """``{(src, dst, cause): pages}`` of the native counters, over the layer groups."""
    moved = {}
    for src, dst, _, cause, pages in native.get_level_counters()["moved"]:
        key = (int(src), int(dst), str(cause))
        moved[key] = moved.get(key, 0) + int(pages)
    return moved


@needs_gpu
@pytest.mark.parametrize("family", list(FAMILIES))
def test_each_transfer_result_and_the_cause_in_the_native_counters(family):
    """NOT_ALLOWED (a block still written; a cell nobody defined), MOVED, ALREADY_THERE, NO_PAGE, BUSY (a holder
    locked the block); a block two running requests hold moves once for the one that asks; a suspended request's
    blocks move too. Every page that moved is counted under cause ALGORITHM."""
    builder, block, max_tokens, request_of, prefill, commit = FAMILIES[family]
    method = Declares()
    kv = _kv({"gpu_lo_fraction": 0.5}, max_tokens=max_tokens, event_buffer_max_size=0)
    manager = _built_by_hand(kv, method, builder=builder, max_batch_size=4)
    try:
        method.bind_kv_cache_managers(manager)
        api, native = method.kv, manager.impl
        group = api.default_layer_group()
        assert api.matrix.rows() == [[".", "A enc"], ["-", "."]]
        blocks = 6
        prompt = [100000 + token for token in range(blocks * block + 5)]
        first = request_of(1, prompt)
        prefill(manager, first)
        assert api.transfer({first: [1, 2]}, "gpu.lo") == {
            1: [NOT_ALLOWED, NOT_ALLOWED]
        }  # not committed yet
        commit(manager, first)
        info = api.blocks(first)
        assert info.level.tolist()[:blocks] == [0] * blocks and info.committed[:blocks].all()
        # The order asked is kept; block 6 is committed and not full; block 9 does not exist.
        assert api.transfer({first: [3, 1, blocks, 9]}, "gpu.lo") == {
            1: [MOVED, MOVED, NOT_ALLOWED, NO_PAGE]
        }
        assert api.transfer({1: [1, 2]}, "gpu.lo") == {1: [ALREADY_THERE, MOVED]}
        # A cell nobody defined: a low page is not moved up again (the native manager says the same).
        assert api.transition("gpu.lo", "gpu.hi")[0] == "forbidden"
        assert api.transfer({1: [1, 3]}, "gpu.hi") == {1: [NOT_ALLOWED, NOT_ALLOWED]}
        refused = native.transfer_blocks(
            [manager.kv_cache_map[1]], [[1, 3]], CacheLevel(0), layer_group_ids=[group]
        )
        assert refused == [[NativeResult.NOT_ALLOWED] * 2]
        assert api.blocks(first).level.tolist()[:blocks] == [0, 1, 1, 1, 0, 0]
        # A second running request shares the prompt's pages; a holder may lock a block against moves.
        second = request_of(2, prompt + [7, 8, 9])
        prefill(manager, second)
        commit(manager, second)
        assert api.shared_with(second)[4] == (1,)
        assert api.set_move_lock(first, [4]) == 1
        assert api.transfer({2: [4]}, "gpu.lo") == {2: [BUSY]}
        assert api.set_move_lock(first, [4], locked=False) == 1
        # By default the method that asks moves it: once, and the other holder reads it in gpu.lo.
        assert api.transfer({2: [4]}, "gpu.lo") == {2: [MOVED]}
        assert (
            api.blocks(first).level.tolist()[4] == 1 and api.blocks(second).level.tolist()[4] == 1
        )
        manager.free_resources(second)
        manager.suspend_request(first)
        assert not api.is_running(first) and api.transfer({1: [0]}, "gpu.lo") == {1: [MOVED]}
        manager.free_resources(first)
        assert _moved(native) == {(0, 1, "ALGORITHM"): 5}
        state = manager._cache_levels_mover.state()
        assert (
            state["migration_op_pages"]["ENCODE_LOW"] == 5
            and state["migration_op_pages"]["DECODE_LOW"] == 0
        )
        assert state["pages_moved"] == 5 and state["shared_move_calls"] == 1
    finally:
        manager.shutdown()


class _CellConfig(KvLevelMethodConfig):
    algorithm: Literal["test_cell_method"] = Field(default="test_cell_method")


class EveryOtherBlock(KvLevelPolicy):
    """A future method in a few lines: it defines gpu.hi -> gpu.lo with ``level_transition_cells`` and moves every
    other committed full block there at the step end."""

    def __init__(self):
        super().__init__(_CellConfig())
        self.answers = []

    @property
    def level_transition_cells(self):
        return {(GPU_HI, GPU_LO): "algorithm"}

    def on_step_end(self, requests, step=None, **kwargs):
        for request in requests:
            full = self.committed_tokens(request) // self.kv.tokens_per_block
            blocks = [
                block
                for block in range(1, full - 1, 2)
                if self.kv.blocks(request).level[block] == 0
            ]
            if blocks:
                self.answers += self.kv.transfer({request: blocks}, GPU_LO)[request_id_of(request)]


@needs_gpu
def test_a_method_defines_a_cell_with_level_transition_cells_and_moves_pages_along_it():
    method = EveryOtherBlock()
    manager = _built_by_hand(_kv({"gpu_lo_fraction": 0.5}), method)
    try:
        method.bind_kv_cache_managers(manager)
        assert [name for name, _ in _levels_of(manager)] == [GPU_HI, GPU_LO]
        assert method.kv.transition(GPU_HI, GPU_LO)[
            0
        ] == "algorithm" and method.kv.transfer_allowed(GPU_HI, GPU_LO)
        pages = _Pages(manager, 20261290)
        request = _request(1, list(range(1000, 1000 + 10 * BLOCK)))
        _prefill_pass(manager, method, request, 10 * BLOCK, pages.write_new_blocks)
        assert method.kv.block_levels(request) == [GPU_HI, GPU_LO] * 4 + [GPU_HI] * 2
        assert method.answers == [TransferResult.MOVED] * 4
        assert manager._cache_levels_mover.state()["migration_op_pages"]["ENCODE_LOW"] == 4
        pages.check([1], 10)
        method.free_resources(request)
        manager.free_resources(request)
    finally:
        manager.shutdown()


class _SplitConfig(KvLevelMethodConfig):
    algorithm: Literal["test_level_shares"] = Field(default="test_level_shares")


class OwnSplit(KvLevelPolicy):
    """A method that defines its cell with ``level_transition_cells`` and the split of its levels with
    ``level_shares``: main's two hooks of ``KVCacheCompressionManager`` for the cache levels."""

    def __init__(self, shares):
        super().__init__(_SplitConfig())
        self.shares = shares
        self.asked = 0

    @property
    def level_transition_cells(self):
        return {(GPU_HI, GPU_LO): "algorithm"}

    def level_shares(self, manager):
        self.asked += 1
        return self.shares


def _built_with(method, cache_levels=None):
    """A manager built with ``method`` handed over as its codec provider (the executor's builder by hand)."""
    method.codec_provider = codec.CacheLevelsRecordCodecProvider()
    return _dsa_manager(
        kv_cache_config=_kv(cache_levels, max_tokens=4096, host_bytes=64 << 20),
        cold_page_codec_provider=method,
    )


def _lo_share(quota, hardware):
    return quota[f"{hardware}.lo"] / (quota[f"{hardware}.hi"] + quota[f"{hardware}.lo"])


@needs_gpu
def test_a_method_sets_the_split_of_its_levels_with_level_shares():
    """``level_shares`` gives the low-precision share of each hardware when the levels are built, and the level
    quotas of the built manager follow it; a share the user writes in ``kv_cache_config.cache_levels`` wins over it,
    and a share out of range is refused as the configuration refuses it."""
    mine = "default of test_level_shares"
    method = OwnSplit({"gpu": 0.25, "host": 0.75})
    manager = _built_with(method)
    try:
        assert method.asked == 1  # once, while the manager plans its levels
        plan, quota = _plan_and_quota(manager)
        assert plan.names == ("gpu.hi", "gpu.lo", "host.hi", "host.lo")
        assert plan.shares == (("gpu", 0.25, mine), ("host", 0.75, mine))
        assert _lo_share(quota, "gpu") == pytest.approx(0.25, abs=1e-6)
        assert _lo_share(quota, "host") == pytest.approx(0.75, abs=1e-6)
        # gpu.hi holds the longest request (2048 of 4096 tokens) beside that gpu.lo: built as the method says.
        assert (
            manager._cache_levels_default_fit["rebuilds"] == 0
            and manager._cache_levels.low_fraction == 0.25
        )
    finally:
        manager.shutdown()
    cache_levels_switch.new_executor()
    manager = _built_with(OwnSplit({"gpu": 0.25, "host": 0.75}), {"gpu_lo_fraction": 0.5})
    try:
        plan, quota = _plan_and_quota(manager)
        assert plan.shares == (("gpu", 0.5, "given"), ("host", 0.75, mine))
        assert _lo_share(quota, "gpu") == pytest.approx(0.5, abs=1e-6)
        assert _lo_share(quota, "host") == pytest.approx(0.75, abs=1e-6)
    finally:
        manager.shutdown()
    cache_levels_switch.new_executor()
    with pytest.raises(
        ValueError, match=r"level_shares\(\)\['gpu'\]=1.0 of the method 'test_level_shares' is out"
    ):
        _built_with(OwnSplit({"gpu": 1.0}))


def _plan_and_quota(manager):
    plan = manager._level_plan
    quota = {spec.name: int(spec.quota) for spec in plan.levels}
    return plan, quota

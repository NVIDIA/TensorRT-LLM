# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the Inkling 2 KV cache manager: block reuse refused, convolution slot ownership,
the step buffers against the KV cache's retention, and the check that a window kind's layers share
their pages."""

import re
from types import SimpleNamespace

import pytest
from _inkling2_cpu_manager import cpu_manager, stub_pages

from tensorrt_llm._torch.modeling_v2.models.inkling2.inkling_2_small_nvfp4__sm_103__tep4 import (
    cache,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheManagerV2,
    _max_admissible_sequences,
)
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

#: The managers below slide layer 0 over 8 tokens; layer 1 is global; 4 tokens per block.
_WINDOW = 8
_TOKENS_PER_BLOCK = 4


def _batch(*request_ids):
    return SimpleNamespace(
        all_requests=lambda: [SimpleNamespace(py_request_id=r) for r in request_ids]
    )


def test_block_reuse_is_refused_before_any_allocation(monkeypatch):
    def base_init(self, *args, **kwargs):
        self.enable_block_reuse = True
        self.gen_preemption_headroom = 0

    monkeypatch.setattr(KVCacheManagerV2, "__init__", base_init)
    # Anything past the refusal would read the config or allocate on the GPU.
    with pytest.raises(ValueError, match="enable_block_reuse"):
        cache.Inkling2KVCacheManager(
            pretrained_config=SimpleNamespace(), mapping=None, max_batch_size=4
        )


@pytest.mark.parametrize(
    "disable_overlap_scheduler, admissible",
    [(True, 23 + 9), (False, 2 * 23 + 9)],
    ids=["overlap_off", "overlap_on"],
)
def test_conv_slots_cover_every_sequence_the_manager_admits(
    monkeypatch, disable_overlap_scheduler, admissible
):
    """Paused requests (GEN preemption headroom 9) and, under the overlap scheduler, retiring ones
    hold their windows too: the pool is the base manager's admission count plus the spares."""
    mapping = Mapping(world_size=4, tp_size=4, moe_tp_size=1, moe_ep_size=4)
    manager = cpu_manager(
        monkeypatch,
        admissible=_max_admissible_sequences(
            23,
            mapping,
            is_disagg=False,
            disable_overlap_scheduler=disable_overlap_scheduler,
            gen_preemption_headroom=9,
        ),
        max_batch_size=23,
        mapping=mapping,
    )
    slots_total = admissible + cache.SPARE_SLOTS
    assert manager.num_conv_slots == slots_total
    assert all(t.shape[0] == slots_total for t in manager.conv_state(1).values())

    resident = [f"request-{i}" for i in range(admissible)]
    manager.prepare_resources(_batch(*resident))
    slots = manager._conv_slots.lookup(resident)
    assert len(set(slots)) == admissible
    # The earliest owners keep their slots while the rest are resident.
    manager.prepare_resources(_batch(*resident[:3]))
    assert manager._conv_slots.lookup(resident[:3]) == slots[:3]
    # The spare slots (CUDA-graph padding, warmup) are still there.
    spares = [f"spare-{i}" for i in range(cache.SPARE_SLOTS)]
    manager.prepare_resources(_batch(*spares))
    assert len(set(manager._conv_slots.lookup(spares))) == cache.SPARE_SLOTS
    with pytest.raises(RuntimeError, match=f"all {slots_total} short-convolution slots are in use"):
        manager.prepare_resources(_batch("one-too-many"))


def test_slots_are_taken_when_resources_are_prepared_and_released_with_the_cache(monkeypatch):
    manager = cpu_manager(monkeypatch)
    monkeypatch.setattr(KVCacheManagerV2, "free_resources", lambda self, request, pin: None)
    with pytest.raises(RuntimeError, match="request 7 holds no short-convolution slot"):
        manager._conv_slots.lookup([7])
    manager.prepare_resources(_batch(7, 8))
    a, b = manager._conv_slots.lookup([7, 8])
    assert a != b
    manager.free_resources(SimpleNamespace(py_request_id=7))
    with pytest.raises(RuntimeError, match="request 7 holds no short-convolution slot"):
        manager._conv_slots.lookup([7])
    manager.prepare_resources(_batch(9))
    assert manager._conv_slots.lookup([9]) == [a]


def test_dummy_requests_take_slots_and_padding_rows_share_one(monkeypatch):
    """Warmup and CUDA-graph padding requests come from `add_dummy_requests` and never pass
    `prepare_resources`; a padded batch repeats the padding request, so its rows share a slot."""
    manager = cpu_manager(monkeypatch)

    def base_add(self, request_ids, *args, **kwargs):
        if kwargs.get("fail"):
            return None
        return [SimpleNamespace(py_request_id=r) for r in request_ids]

    monkeypatch.setattr(KVCacheManagerV2, "add_dummy_requests", base_add)
    assert manager.add_dummy_requests([0, 1], token_nums=[4, 4]) is not None
    assert manager.add_dummy_requests([5], fail=True) is None
    padding = 2**64 - 1
    manager.add_dummy_requests([padding], is_gen=True)
    slots = manager._conv_slots.lookup([0, 1, padding, padding])
    assert len(set(slots[:3])) == 3 and slots[2] == slots[3]
    with pytest.raises(RuntimeError, match="request 5 holds no short-convolution slot"):
        manager._conv_slots.lookup([5])


def test_a_released_slot_goes_to_the_next_request_and_others_keep_theirs():
    slots = cache.ConvSlots(3)
    a, b = slots.acquire(["a", "b"])
    assert a != b
    # A live request, paused or not, keeps its slot from step to step.
    assert slots.acquire(["b", "a"]) == [b, a]
    slots.release("a")
    (c,) = slots.acquire(["c"])
    assert c == a
    assert slots.acquire(["b", "c"]) == [b, c]
    # Releasing a request that holds no slot changes nothing.
    slots.release("never-seen")
    slots.release("a")
    assert slots.acquire(["b", "c"]) == [b, c]


def test_slots_run_out_only_when_every_one_is_held():
    slots = cache.ConvSlots(2)
    slots.acquire(["a", "b"])
    with pytest.raises(RuntimeError, match="all 2 short-convolution slots are in use"):
        slots.acquire(["c"])
    slots.release("b")
    assert slots.acquire(["c"]) == [1]


# ------------------------------------------------------------------------------- step buffers


def _staged(monkeypatch, sliding, full, cached, new):
    """Stage one step of requests 0.. on a manager whose base returns these page rows; the step
    buffers' rows `[kind][R, W]` and slots."""
    manager = cpu_manager(
        monkeypatch, tokens_per_block=_TOKENS_PER_BLOCK, sliding_window_size=_WINDOW
    )
    stub_pages(manager, sliding, full)
    request_ids = list(range(len(cached)))
    manager.prepare_resources(_batch(*request_ids))
    manager.stage_step(request_ids, cached, new)
    width = max(-(-(c + n) // _TOKENS_PER_BLOCK) for c, n in zip(cached, new))
    rows = len(cached)
    tables = manager.step_tables[:, :rows, :width].tolist()
    return manager, tables, manager.step_slots[:rows].tolist()


@pytest.mark.parametrize("history", [20, 23], ids=["window_starts_in_block_3", "in_block_4"])
def test_pages_recycled_before_the_window_are_not_read(monkeypatch, history):
    """A decode step at `history` reads tokens `history - 7 .. history`: from block 3 at 20 and
    from block 4 at 23, where block 3 may be gone too."""
    first = (history + 1 - _WINDOW) // _TOKENS_PER_BLOCK
    sliding = [-1] * first + list(range(first, 6))
    manager, (sliding_table, full_table), slots = _staged(
        monkeypatch,
        sliding=[sliding, [10, 11]],
        full=[list(range(6)), [10, 11]],
        cached=[history, 0],
        new=[1, 6],
    )
    # A table is as wide as the step's longest read; a shorter request's row ends in -1.
    assert sliding_table == [sliding, [10, 11, -1, -1, -1, -1]]
    assert full_table == [list(range(6)), [10, 11, -1, -1, -1, -1]]
    assert slots == manager._conv_slots.lookup([0, 1])


@pytest.mark.parametrize(
    "sliding, full, hole",
    [
        ([-1, -1, -1, -1, 4, 5], list(range(6)), "layer 0: request 0 reads KV cache block 3,"),
        ([-1, -1, -1, 3, 4, 5], [-1, 1, 2, 3, 4, 5], "layer 1: request 0 reads KV cache block 0,"),
        ([-1, -1, -1, 3, 4, 5], [0, 1, 2, 3, 4], "layer 0: request 0 reads KV cache block 5,"),
    ],
    ids=["sliding_page_inside_the_window", "global_page", "row_shorter_than_the_read"],
)
def test_a_missing_page_the_step_reads_is_an_error(monkeypatch, sliding, full, hole):
    with pytest.raises(RuntimeError, match=re.escape(hole)):
        _staged(monkeypatch, sliding=[sliding], full=[full], cached=[20], new=[1])


@pytest.mark.parametrize(
    "history, chunk, first_block",
    [(10, 6, 0), (20, 6, 3), (30, 2, 5)],
    ids=["window_reaches_block_0", "window_starts_in_block_3", "window_starts_in_block_5"],
)
def test_a_prefill_chunk_reads_the_window_of_its_first_token(
    monkeypatch, history, chunk, first_block
):
    """A chunk of `chunk` tokens after `history` cached ones reads keys from `history - 7` on:
    the window of its first token, which the manager keeps."""
    blocks = -(-(history + chunk) // _TOKENS_PER_BLOCK)
    kept = [-1] * first_block + list(range(first_block, blocks))
    _, (sliding_table, _), _ = _staged(
        monkeypatch, sliding=[kept], full=[list(range(blocks))], cached=[history], new=[chunk]
    )
    assert sliding_table == [kept]
    if first_block < blocks - 1:
        recycled = [-1] * (first_block + 1) + kept[first_block + 1 :]
        with pytest.raises(RuntimeError, match=f"reads KV cache block {first_block},"):
            _staged(
                monkeypatch,
                sliding=[recycled],
                full=[list(range(blocks))],
                cached=[history],
                new=[chunk],
            )


@pytest.mark.parametrize("moved", [False, True], ids=["shared", "layer_1_elsewhere"])
def test_the_first_step_checks_that_a_window_kinds_layers_share_pages(monkeypatch, moved):
    """The step tables hold one table per window kind, read by every layer of that kind. Layers 0
    and 1 slide and layer 2 is global; layer 1's pages must be layer 0's."""
    manager = cpu_manager(
        monkeypatch,
        tokens_per_block=_TOKENS_PER_BLOCK,
        sliding_window_size=_WINDOW,
        num_hidden_layers=3,
        local_layer_ids=[0, 1],
    )
    stub_pages(manager, sliding=[[0, 1, 2]], full=[[3, 4, 5]])
    pages_of_kind = manager.get_batch_cache_indices

    def pages(request_ids, layer_idx=None, num_blocks_per_seq=None):
        rows = pages_of_kind(request_ids, layer_idx, num_blocks_per_seq)
        return [[p + 10 for p in row] for row in rows] if moved and layer_idx == 1 else rows

    manager.get_batch_cache_indices = pages
    manager.prepare_resources(_batch(0))
    if moved:
        with pytest.raises(RuntimeError, match="layer 1's KV cache pages differ from layer 0's"):
            manager.stage_step([0], [8], [1])
    else:
        manager.stage_step([0], [8], [1])
        assert manager.step_tables[:, 0, :3].tolist() == [[0, 1, 2], [3, 4, 5]]

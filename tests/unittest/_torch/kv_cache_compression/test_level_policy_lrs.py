# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Least-recently-selected level policy, against a fake level API and a fake selection source.

No cache manager is built and no GPU is used.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from tensorrt_llm._torch.kv_cache_compression.level_policy import (
    BlockInfo,
    LeastRecentlySelectedPolicy,
    LevelInfo,
    TransferResult,
    create_level_policy,
)

pytestmark = pytest.mark.cpu_only

MOVED, ALREADY_THERE = TransferResult.MOVED, TransferResult.ALREADY_THERE
BUSY, NO_SPACE = TransferResult.BUSY, TransferResult.NO_SPACE
NOT_ALLOWED = TransferResult.NOT_ALLOWED
TOKENS_PER_BLOCK = 64


class FakeLevelApi:
    """The level API as a policy sees it, with the manager's rules for a transfer.

    A block answers, in this order: a scripted answer if one is queued; BUSY while it is in `locked`;
    NOT_ALLOWED if it is not committed, is not full or holds a token of the rewind tail; ALREADY_THERE;
    NO_SPACE when `room` is used up (the blocks after it in the same call stay too and are not counted as
    asked); else MOVED. The committed tokens are blocks x block size unless `tokens` says otherwise.
    """

    def __init__(self, rewind_tail_tokens=0, levels=("gpu.hi", "gpu.lo")):
        self.tokens_per_block = TOKENS_PER_BLOCK
        self.rewind_tail_tokens = rewind_tail_tokens
        self.names = tuple(levels)
        self.block_level = {}  # request id -> level name of every block
        self.committed = {}  # request id -> number of committed blocks
        self.tokens = {}  # request id -> committed tokens, where not blocks x block size
        self.script = {}  # (request id, block) -> queued answers
        self.locked = {}  # request id -> blocks another request holds a lock on
        self.room = None  # blocks gpu.lo can still take; None = no limit
        self.used_fraction = 1.0  # of gpu.hi
        self.stats_reads = 0
        self.calls = []  # (request id, first block, last block, level): the runs of every transfer
        self.answers = []  # (request id, block, answer) of every block ever asked for, in order

    def add_request(self, request_id, blocks, committed=None, dummy=False):
        self.block_level[request_id] = ["gpu.hi"] * blocks
        self.committed[request_id] = blocks if committed is None else committed
        return SimpleNamespace(py_request_id=request_id, is_dummy=dummy)

    def answer(self, request_id, block, *results):
        self.script[(request_id, block)] = list(results)

    def asked(self, request_id=1):
        return [block for owner, block, _ in self.answers if owner == request_id]

    def blocks_in(self, request_id, level):
        return [block for block, name in enumerate(self.block_level[request_id]) if name == level]

    @staticmethod
    def _id(request):
        return request if isinstance(request, int) else request.py_request_id

    def levels(self, layer_group=None):
        self.stats_reads += 1
        evictable = round(1000 * (1 - self.used_fraction))
        return tuple(
            LevelInfo(
                name=name,
                index=index,
                hardware=name.split(".")[0],
                precision=name.split(".")[1],
                is_device=name.startswith("gpu"),
                read_in_place=name == "gpu.lo",
                quota_bytes=1000,
                free_bytes=0,
                evictable_bytes=evictable if index == 0 else 0,
            )
            for index, name in enumerate(self.names)
        )

    def transition(self, src, dst):
        return ("algorithm" if (src, dst) == ("gpu.hi", "gpu.lo") else "return"), None

    def transfer_allowed(self, src, dst):
        return (src, dst) == ("gpu.hi", "gpu.lo") and src in self.names and dst in self.names

    def block_counter_names(self):
        return ()

    def is_running(self, request):
        return self._id(request) in self.block_level

    def blocks(self, request, layer_group=None, *, sharers=False):
        names = self.block_level[self._id(request)]
        info = BlockInfo.empty(len(names))
        info.level = np.asarray([-1 if name is None else self.names.index(name) for name in names], dtype=np.int8)
        return info

    def num_committed_blocks(self, request):
        return self.committed[self._id(request)]

    def num_committed_tokens(self, request):
        request_id = self._id(request)
        return self.tokens.get(request_id, self.committed[request_id] * self.tokens_per_block)

    def transfer(self, blocks, level, *, layer_groups=None, evict=True):
        answers = {}
        for request, wanted in blocks.items():
            request_id = self._id(request)
            wanted = [int(block) for block in wanted]
            first = None
            for position, block in enumerate(wanted):  # the runs of the call, for the tests that count them
                if first is None:
                    first = block
                if position + 1 == len(wanted) or wanted[position + 1] != block + 1:
                    self.calls.append((request_id, first, block, level))
                    first = None
            committed = self.committed[request_id]
            movable_end = max(0, self.num_committed_tokens(request_id) - self.rewind_tail_tokens)
            movable_end = min(committed, movable_end // self.tokens_per_block)
            results, full = [], False
            for block in wanted:
                if full:
                    results.append(NO_SPACE)  # served in the order given: once the level is full, the rest stays
                    continue
                queued = self.script.get((request_id, block))
                if queued:
                    result = queued.pop(0)
                elif block in self.locked.get(request_id, ()):
                    result = BUSY
                elif block >= movable_end:
                    result = NOT_ALLOWED
                elif self.block_level[request_id][block] == level:
                    result = ALREADY_THERE
                elif self.room == 0:
                    result = NO_SPACE
                else:
                    result = MOVED
                if result is MOVED:
                    self.block_level[request_id][block] = level
                    if self.room is not None:
                        self.room -= 1
                full = result is NO_SPACE
                results.append(result)
                self.answers.append((request_id, block, result))
            answers[request_id] = results
        return answers


class FakeSelectionSource:
    """Selections by step: {step: {request id: [block, ...]}}; steps count from 1."""

    def __init__(self, by_step=None):
        self.by_step = by_step or {}
        self.step = 0
        self.read_at = []

    def selected_blocks(self, scheduled_batch):
        self.read_at.append(self.step)
        return self.by_step.get(self.step, {})


def lrs_config(**overrides):
    values = dict(
        name="least_recently_selected",
        changes_physical_kv_length=False,
        period=4,
        sample_period=1,
        hot_fraction=0.8,
        protect_first_n=0,
        protect_last_n=0,
        max_blocks_per_round=64,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def make_policy(api=None, source=None, **config):
    api = api if api is not None else FakeLevelApi()
    source = source if source is not None else FakeSelectionSource()
    policy = LeastRecentlySelectedPolicy(lrs_config(**config), selection_source=source)
    policy.bind_level_api(api)
    api.stats_reads = 0  # binding reads the level list once
    return policy, api, source


def start(policy, api, request_id=1, blocks=0, committed=None):
    request = api.add_request(request_id, blocks, committed)
    policy.on_request_init(request)
    return request


def generation_steps(policy, source, requests, steps):
    batch = SimpleNamespace(generation_requests=list(requests))
    for _ in range(steps):
        source.step += 1
        policy.on_generation_step_end(batch)


# ---------------------------------------------------------------------------------------------


def test_no_move_below_hot_fraction():
    policy, api, source = make_policy(hot_fraction=0.8)
    request = start(policy, api, blocks=20)

    api.used_fraction = 0.8  # not fuller than hot_fraction
    generation_steps(policy, source, [request], 12)
    assert api.calls == [] and api.stats_reads == 3

    api.used_fraction = 0.81
    generation_steps(policy, source, [request], 4)
    assert api.blocks_in(1, "gpu.lo") == list(range(20))


def test_coldest_blocks_first():
    # Block 0 is never selected; blocks 1, 2, 3 are selected at steps 1, 5, 9.
    source = FakeSelectionSource({1: {1: [1]}, 5: {1: [2]}, 9: {1: [3]}})
    policy, api, source = make_policy(source=source, period=10, max_blocks_per_round=1)
    request = start(policy, api, blocks=4)

    generation_steps(policy, source, [request], 40)  # four rounds, one block each
    assert api.asked() == [0, 1, 2, 3]  # never selected first, then by age of the last selection

    # A block that is selected again is young again; equally cold blocks go in sequence order.
    source = FakeSelectionSource({1: {1: [0, 1, 2]}, 2: {1: [0]}, 3: {1: np.array([0, 4])}})
    policy, api, source = make_policy(source=source, period=4, max_blocks_per_round=2)
    request = start(policy, api, blocks=6)
    generation_steps(policy, source, [request], 12)
    assert [(first, last) for _, first, last, _ in api.calls] == [
        (3, 3),  # round 1: the two blocks that were never selected
        (5, 5),
        (1, 2),  # round 2: selected at step 1 only
        (0, 0),  # round 3: selected at step 3
        (4, 4),
    ]


def test_protected_ranges():
    # 100 tokens at each end: 2 whole blocks at the start, and from the block that holds the
    # 100th-last committed token (block 18 of 20) to the end.
    policy, api, source = make_policy(protect_first_n=100, protect_last_n=100)
    request = start(policy, api, blocks=20)
    generation_steps(policy, source, [request], 12)
    assert api.asked() == list(range(2, 18))

    # The tail speculative decoding may rewind is protected even when protect_last_n is smaller.
    api = FakeLevelApi(rewind_tail_tokens=5 * TOKENS_PER_BLOCK)
    policy, api, source = make_policy(api, protect_first_n=100, protect_last_n=100)
    request = start(policy, api, blocks=20)
    generation_steps(policy, source, [request], 12)
    assert api.asked() == list(range(2, 15))
    assert NOT_ALLOWED not in [result for _, _, result in api.answers]

    # Only committed blocks, and nothing at all when the protected ranges meet.
    policy, api, source = make_policy(protect_first_n=100, protect_last_n=100)
    request = start(policy, api, blocks=20, committed=10)
    generation_steps(policy, source, [request], 4)
    assert api.asked() == list(range(2, 8))
    policy, api, source = make_policy(protect_first_n=640, protect_last_n=640)
    request = start(policy, api, blocks=20)
    generation_steps(policy, source, [request], 12)
    assert api.calls == []


def test_only_gpu_hi_blocks():
    policy, api, source = make_policy()
    request = start(policy, api, blocks=12)
    api.block_level[1][5:9] = ["gpu.lo"] * 4  # moved earlier, by this request or one that shared them
    api.block_level[1][10] = None  # a block without a page
    generation_steps(policy, source, [request], 8)

    assert api.asked() == [0, 1, 2, 3, 4, 9, 11]
    assert ALREADY_THERE not in [result for _, _, result in api.answers]


def test_period_and_sample_period():
    policy, api, source = make_policy(period=6, sample_period=3, max_blocks_per_round=1)
    request = start(policy, api, blocks=20)
    generation_steps(policy, source, [request], 18)

    assert source.read_at == [3, 6, 9, 12, 15, 18]  # the selection is read every sample_period
    assert api.stats_reads == 3  # a round every period steps
    assert api.asked() == [0, 1, 2]


def test_budget_shared_across_requests():
    policy, api, source = make_policy(max_blocks_per_round=6)
    first = start(policy, api, request_id=1, blocks=4)
    second = start(policy, api, request_id=2, blocks=10)

    generation_steps(policy, source, [first, second], 4)  # round 1
    assert api.asked(1) == [0, 1, 2, 3]
    assert api.asked(2) == [0, 1]  # what was left of the round's 6 blocks

    generation_steps(policy, source, [first, second], 4)  # round 2
    assert len(api.answers) == 12
    assert api.asked(2) == list(range(8))

    # NO_SPACE ends the round: gpu.lo is full, the other requests are not asked.
    policy, api, source = make_policy(max_blocks_per_round=6)
    first = start(policy, api, request_id=1, blocks=4)
    second = start(policy, api, request_id=2, blocks=10)
    api.room = 3
    generation_steps(policy, source, [first, second], 4)
    assert [result for _, _, result in api.answers] == [MOVED, MOVED, MOVED, NO_SPACE]
    assert api.asked(2) == []
    api.room = None
    generation_steps(policy, source, [first, second], 4)
    assert api.blocks_in(1, "gpu.lo") == [0, 1, 2, 3]  # the block without room moved a round later


def test_busy_blocks_back_off():
    # The shared prompt (blocks 0..3) is locked by another request and never selected, so it is
    # the coldest. It must not use up every round.
    source = FakeSelectionSource({1: {1: list(range(4, 12))}})
    policy, api, source = make_policy(source=source, period=2, max_blocks_per_round=4)
    request = start(policy, api, blocks=12)
    api.locked[1] = {0, 1, 2, 3}

    generation_steps(policy, source, [request], 2)  # round 1
    assert api.answers == [(1, block, BUSY) for block in range(4)]
    generation_steps(policy, source, [request], 2)  # round 2: the next coldest blocks move
    assert api.answers[4:] == [(1, block, MOVED) for block in range(4, 8)]
    generation_steps(policy, source, [request], 2)  # round 3
    assert api.blocks_in(1, "gpu.lo") == list(range(4, 12))

    generation_steps(policy, source, [request], 4)  # rounds 4 and 5: still left alone
    assert len(api.answers) == 12
    generation_steps(policy, source, [request], 2)  # round 6: asked again
    assert api.answers[12:] == [(1, block, BUSY) for block in range(4)]

    api.locked[1].clear()
    generation_steps(policy, source, [request], 10)  # rounds 7..11
    assert api.blocks_in(1, "gpu.lo") == list(range(12))


def test_other_blocks_move_while_a_long_prefix_stays_busy():
    # A shared prompt of 40 blocks stays locked and is never selected, so it is the coldest.
    # The request's own 20 blocks were selected once. 4 blocks per round, a round per step.
    source = FakeSelectionSource({1: {1: list(range(40, 60))}})
    policy, api, source = make_policy(source=source, period=1, max_blocks_per_round=4)
    request = start(policy, api, blocks=60)
    api.locked[1] = set(range(40))

    # From round 6 on, 4 locked blocks per round are candidates again. They are colder than
    # every other block: ordered by coldness alone, 20 locked blocks (5 rounds x 4 blocks) fill
    # every round for ever. Blocks that never came back BUSY go first.
    generation_steps(policy, source, [request], 10)
    assert api.asked() == list(range(40))  # each locked block once, none twice
    generation_steps(policy, source, [request], 5)
    assert api.blocks_in(1, "gpu.lo") == list(range(40, 60))

    # The locked blocks are not dropped: each is asked again in turn, and moves once unlocked.
    seen = len(api.answers)
    generation_steps(policy, source, [request], 10)
    assert api.asked()[seen:] == list(range(40))
    api.locked[1].clear()  # the other request finished
    generation_steps(policy, source, [request], 10)
    assert api.blocks_in(1, "gpu.lo") == list(range(60))


def test_unlocked_blocks_move_although_colder_blocks_stay_busy():
    # Blocks 0..19 stay locked. Blocks 20..27 are locked at first (shared with a request that
    # then finishes) and were selected once, so they are less cold than the first 20.
    source = FakeSelectionSource({1: {1: list(range(20, 28))}})
    policy, api, source = make_policy(source=source, period=1, max_blocks_per_round=4)
    request = start(policy, api, blocks=28)
    api.locked[1] = set(range(28))
    generation_steps(policy, source, [request], 7)
    assert api.asked() == list(range(28))  # every block came back BUSY once

    # Among blocks that came back BUSY the one that has waited longest goes first. By coldness
    # the 20 blocks that stay locked would take every round and blocks 20..27 would never be
    # asked again.
    api.locked[1] = set(range(20))
    generation_steps(policy, source, [request], 7)
    assert api.blocks_in(1, "gpu.lo") == list(range(20, 28))


@pytest.mark.parametrize("locked_blocks", [320, 2000])
def test_long_busy_prefix_with_the_default_limits(locked_blocks):
    # 64 blocks per round, a back-off of 4 rounds: 320 locked blocks (a shared prompt of 10,240
    # tokens at 32 tokens per block) are enough to fill every round when ordered by coldness.
    own = list(range(locked_blocks, locked_blocks + 100))
    source = FakeSelectionSource({1: {1: own}})
    policy, api, source = make_policy(source=source, period=1)
    request = start(policy, api, blocks=locked_blocks + 100)
    api.locked[1] = set(range(locked_blocks))

    generation_steps(policy, source, [request], locked_blocks // 64 + 4)
    assert api.blocks_in(1, "gpu.lo") == own


def test_protected_tail_when_the_partial_last_block_is_committed():
    # 5 blocks and 24 tokens. Committing has stopped, so the cache committed the partial block 5
    # and counts it: 6 committed blocks, 344 committed tokens. The last 64 tokens begin in
    # block 4; counted in blocks (384 tokens) they would begin in block 5.
    policy, api, source = make_policy(protect_last_n=TOKENS_PER_BLOCK)
    request = start(policy, api, blocks=6)
    api.tokens[1] = 5 * TOKENS_PER_BLOCK + 24
    generation_steps(policy, source, [request], 8)
    assert api.asked() == [0, 1, 2, 3]

    # Nothing protected: the partial block itself is not asked for, because it cannot move.
    policy, api, source = make_policy()
    request = start(policy, api, blocks=6)
    api.tokens[1] = 5 * TOKENS_PER_BLOCK + 24
    generation_steps(policy, source, [request], 8)
    assert api.answers == [(1, block, MOVED) for block in range(5)]

    # The other way round, tokens can be committed ahead of their blocks (here 7 blocks' worth
    # with 5 committed blocks). A block that is not committed is not asked for.
    policy, api, source = make_policy()
    request = start(policy, api, blocks=8, committed=5)
    api.tokens[1] = 7 * TOKENS_PER_BLOCK + 10
    generation_steps(policy, source, [request], 8)
    assert api.answers == [(1, block, MOVED) for block in range(5)]


def test_selection_source_padding_is_ignored():
    # A top-k buffer pads its rows with -1. Used as an index, -1 marks the last block as selected.
    source = FakeSelectionSource({2: {1: [-1, 1, 2, 3, 4, -1]}, 3: {2: [-1]}})
    policy, api, source = make_policy(source=source, period=1, max_blocks_per_round=1)
    request = start(policy, api, blocks=6)
    generation_steps(policy, source, [request], 2)
    # Round 1: nothing is selected yet, the earliest block goes. Round 2: blocks 1..4 were
    # selected, block 5 was not and is the coldest.
    assert api.asked() == [0, 5]

    late = start(policy, api, request_id=2, blocks=0)  # a request without a block so far
    generation_steps(policy, source, [request, late], 1)  # its row is padding only
    assert api.asked(2) == [] and api.asked() == [0, 5, 1]


def test_refused_blocks_are_not_asked_again():
    policy, api, source = make_policy(max_blocks_per_round=2)
    request = start(policy, api, blocks=6)
    api.answer(1, 0, NOT_ALLOWED)

    generation_steps(policy, source, [request], 16)
    assert api.asked().count(0) == 1
    assert api.blocks_in(1, "gpu.lo") == [1, 2, 3, 4, 5]


def test_never_promotes():
    source = FakeSelectionSource({step: {1: [0, 1, 2, 3]} for step in range(1, 40)})
    policy, api, source = make_policy(source=source, max_blocks_per_round=2)
    request = start(policy, api, blocks=12)
    generation_steps(policy, source, [request], 40)

    # Blocks 0..3 are selected at every step and were still moved, last; none ever comes back.
    assert api.blocks_in(1, "gpu.lo") == list(range(12))
    assert {level for _, _, _, level in api.calls} == {"gpu.lo"}
    assert api.asked()[-4:] == [0, 1, 2, 3]


def test_selection_source_is_required():
    policy = LeastRecentlySelectedPolicy(lrs_config())
    with pytest.raises(ValueError) as error:
        policy.bind_level_api(FakeLevelApi())
    assert str(error.value) == (
        "level policy 'least_recently_selected' needs to know which blocks sparse attention "
        "selects, but no selection source is available for this attention backend in this "
        "version. Use another policy, or create the policy with selection_source=."
    )
    # The policy created from the configuration alone has no source either: it cannot start.
    with pytest.raises(ValueError, match="no selection source is available"):
        create_level_policy(lrs_config()).bind_level_api(FakeLevelApi())
    # The missing level is reported first.
    with pytest.raises(ValueError, match=r"needs level\(s\) \['gpu.lo'\]"):
        policy.bind_level_api(FakeLevelApi(levels=("gpu.hi", "host.hi")))


def test_requests_come_and_go():
    source = FakeSelectionSource({1: {1: [30], 2: [0], 9: [0]}})  # 9 is not a request we know
    policy, api, source = make_policy(source=source, max_blocks_per_round=16)
    first = start(policy, api, request_id=1, blocks=4)  # selection beyond its 4 blocks so far
    dummy = api.add_request(2, blocks=8, dummy=True)
    policy.on_request_init(dummy)
    unknown = api.add_request(3, blocks=8)  # never passed to on_request_init

    generation_steps(policy, source, [dummy, unknown, first], 4)
    assert api.asked(1) == [0, 1, 2, 3] and api.asked(2) == [] and api.asked(3) == []

    api.block_level[1] = ["gpu.hi"] * 4
    policy.on_request_finish(first)
    assert policy._records == {}
    generation_steps(policy, source, [first], 8)
    assert len(api.answers) == 4
    policy.on_request_finish(first)  # a second finish is harmless

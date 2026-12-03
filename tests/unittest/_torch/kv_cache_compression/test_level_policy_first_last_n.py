# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""First-N / last-N level policy, the policy base class and the registry, against a fake level API.

No cache manager is built and no GPU is used. The fake applies the rules of ``LevelApi.transfer``: a block
moves when the transition matrix gives the pair to an algorithm, the block is full and committed, its page is
in gpu.hi, and every running request that holds the page names the block in the same call; a page a running
request outside the call holds stays (``BUSY``); blocks are served in the order given and what gpu.lo cannot
take stays (``NO_SPACE``).
The policy on a real manager: ``pyexecutor/kv_cache/test_level_mix_config.py``, ``test_level_mix_capacity.py``
and ``test_level_mix_policy_api.py``.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from tensorrt_llm._torch.kv_cache_compression import level_policy
from tensorrt_llm._torch.kv_cache_compression.level_policy import (
    AdmissionInfo,
    BlockInfo,
    FirstLastNPolicy,
    KvLevelPolicy,
    LevelInfo,
    PressureEvent,
    StepInfo,
    TransferResult,
    WaitForLowGpuRoomPolicy,
    create_level_policy,
    level_policy_class,
    level_policy_transitions,
    register_level_policy,
    unregister_level_policy,
)

pytestmark = pytest.mark.cpu_only

MOVED, ALREADY_THERE = TransferResult.MOVED, TransferResult.ALREADY_THERE
BUSY, NO_SPACE = TransferResult.BUSY, TransferResult.NO_SPACE
NOT_ALLOWED, NO_PAGE = TransferResult.NOT_ALLOWED, TransferResult.NO_PAGE
TOKENS_PER_BLOCK = 64


class FakeLevelApi:
    """The level API as a policy sees it.

    Per request: the page of every block (two requests that reuse a prefix name the same pages), and the
    committed tokens. Per page: its level. ``kinds`` is the transition matrix as far as a test needs it:
    (from, to) -> kind; the default is the matrix of the levels gpu.hi, gpu.lo (, host.*).
    """

    def __init__(self, rewind_tail_tokens=0, levels=("gpu.hi", "gpu.lo"), kinds=None):
        self.tokens_per_block = TOKENS_PER_BLOCK
        self.rewind_tail_tokens = rewind_tail_tokens
        self.names = tuple(levels)
        self.kinds = {("gpu.hi", "gpu.lo"): "algorithm", ("gpu.lo", "gpu.hi"): "return"}
        self.kinds.update(kinds or {})
        self.pages = {}  # request id -> page of every block
        self.tokens = {}  # request id -> committed tokens
        self.level = {}  # page -> level name
        self.running = set()
        self.room = None  # pages gpu.lo can still take; None = no limit
        self.calls = []  # ({request id: [blocks]}, level) of every transfer
        self.counters = {}  # counter name -> {request id: per-block counts}
        self.used_fraction = 1.0  # of gpu.hi
        self._next_page = 0

    # ---- test set-up ----

    def add_request(self, request_id, blocks=0, committed_tokens=None, share=None, shared_blocks=0, dummy=False):
        """A running request of ``blocks`` blocks; its first ``shared_blocks`` are the pages of ``share``."""
        pages = list(self.pages[share][:shared_blocks]) if share is not None else []
        self.pages[request_id] = pages
        self.grow(request_id, blocks - len(pages), commit=False)
        self.tokens[request_id] = blocks * TOKENS_PER_BLOCK if committed_tokens is None else committed_tokens
        self.running.add(request_id)
        return SimpleNamespace(py_request_id=request_id, is_dummy=dummy, is_dummy_request=dummy)

    def grow(self, request_id, blocks=1, commit=True):
        for _ in range(blocks):
            self.level[self._next_page] = "gpu.hi"
            self.pages[request_id].append(self._next_page)
            self._next_page += 1
        if commit:
            self.tokens[request_id] += blocks * TOKENS_PER_BLOCK

    def end(self, request_id):
        self.running.discard(request_id)

    def blocks_in(self, request_id, level):
        return [block for block, page in enumerate(self.pages[request_id]) if self.level[page] == level]

    # ---- the level API ----

    @staticmethod
    def _id(request):
        return request if isinstance(request, int) else request.py_request_id

    def levels(self, layer_group=None):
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
        return self.kinds.get((src, dst), "forbidden"), None

    def transfer_allowed(self, src, dst):
        return src in self.names and dst in self.names and self.kinds.get((src, dst)) in ("algorithm", "both")

    def layer_groups(self):
        return ()

    def is_running(self, request):
        return self._id(request) in self.running

    def num_committed_blocks(self, request):
        return -(-self.tokens[self._id(request)] // TOKENS_PER_BLOCK)

    def num_committed_tokens(self, request):
        return self.tokens[self._id(request)]

    def blocks(self, request, layer_group=None, *, sharers=False):
        pages = self.pages[self._id(request)]
        info = BlockInfo.empty(len(pages))
        info.level = np.asarray([self.names.index(self.level[page]) for page in pages], dtype=np.int8)
        full = self.tokens[self._id(request)] // TOKENS_PER_BLOCK
        info.committed = np.arange(len(pages)) < self.num_committed_blocks(request)
        info.full = np.arange(len(pages)) < full
        return info

    def block_counter_names(self):
        return tuple(sorted(self.counters))

    def register_block_counter(self, name, source):
        self.counters.setdefault(name, {})

    def block_counters(self, request, name):
        count = len(self.pages[self._id(request)])
        counts = np.zeros(count, np.int64)
        given = np.asarray(self.counters[name].get(self._id(request), ()), dtype=np.int64)
        counts[: given.size] = given[:count]
        return counts

    def transfer(self, blocks, level, *, layer_groups=None, evict=True):
        asked = {self._id(request): [int(block) for block in wanted] for request, wanted in blocks.items()}
        self.calls.append(({request_id: list(wanted) for request_id, wanted in asked.items()}, level))
        moved_now = set()
        results = {}
        for request_id, wanted in asked.items():
            answers, full = [], False
            for block in wanted:
                pages = self.pages.get(request_id, [])
                if request_id not in self.running or block < 0 or block >= len(pages):
                    answers.append(NO_PAGE if request_id in self.running else NOT_ALLOWED)
                    continue
                page = pages[block]
                source = self.level[page]
                if page in moved_now:
                    answers.append(MOVED)  # a holder named earlier in this call moved it for all of them
                elif source == level:
                    answers.append(ALREADY_THERE)
                elif not self.transfer_allowed(source, level) or (block + 1) * TOKENS_PER_BLOCK > self.tokens[request_id]:
                    answers.append(NOT_ALLOWED)
                elif not all(
                    other in asked and self.pages[other].index(page) in asked[other]
                    for other in self.running
                    if page in self.pages[other]
                ):
                    answers.append(BUSY)
                elif full or self.room == 0:
                    full = True
                    answers.append(NO_SPACE)
                else:
                    self.level[page] = level
                    moved_now.add(page)
                    if self.room is not None:
                        self.room -= 1
                    answers.append(MOVED)
            results[request_id] = answers
        return results


def first_last_n_config(**overrides):
    values = dict(name="first_last_n", changes_physical_kv_length=False, first_n=128, last_n=128)
    values.update(overrides)
    return SimpleNamespace(**values)


def make_policy(api=None, **config):
    api = api if api is not None else FakeLevelApi()
    policy = FirstLastNPolicy(first_last_n_config(**config))
    policy.bind_level_api(api)
    return policy, api


# ---------------------------------------------------------------------------------------------
# The windows
# ---------------------------------------------------------------------------------------------


def test_first_and_last_window_stay():
    policy, api = make_policy()
    request = api.add_request(1, blocks=20)
    policy.on_step_end([request])
    # 128 tokens = 2 blocks at each end stay; the rest is one transfer of exactly those blocks.
    assert api.blocks_in(1, "gpu.hi") == [0, 1, 18, 19]
    assert api.blocks_in(1, "gpu.lo") == list(range(2, 18))
    assert api.calls == [({1: list(range(2, 18))}, "gpu.lo")]
    assert policy.stats() == {
        "left_behind_blocks": 0,
        "left_behind_requests": 0,
        "retry_calls": 0,
        "pages_moved_on_retry": 0,
        "retry_ms": 0.0,
    }


def test_rounding_to_blocks():
    # first_n rounds up to whole blocks; the kept tail widens to whole blocks.
    policy, api = make_policy(first_n=100, last_n=100)
    request = api.add_request(1, blocks=20)
    policy.on_step_end([request])
    assert policy.first_block == 2
    assert api.blocks_in(1, "gpu.hi") == [0, 1, 18, 19]
    # A window of 0 at either end.
    policy, api = make_policy(first_n=0, last_n=0)
    request = api.add_request(1, blocks=6)
    policy.on_step_end([request])
    assert policy.keep_last == 1  # the newest committed token never moves
    assert api.blocks_in(1, "gpu.lo") == [0, 1, 2, 3, 4]


def test_blocks_slide_out_as_tokens_are_committed():
    policy, api = make_policy()
    request = api.add_request(1, blocks=4)
    policy.on_step_end([request])
    assert api.blocks_in(1, "gpu.lo") == [] and api.calls == []  # nothing outside the two windows yet
    for blocks in range(5, 10):
        api.grow(1)
        policy.on_step_end([request])
        assert api.blocks_in(1, "gpu.lo") == list(range(2, blocks - 2))
        assert api.calls[-1] == ({1: [blocks - 3]}, "gpu.lo")  # only the block that became movable
    # A step that completes no block makes no call.
    calls = len(api.calls)
    api.tokens[1] += 10
    policy.on_step_end([request])
    assert len(api.calls) == calls


def test_only_committed_full_blocks():
    policy, api = make_policy(first_n=0, last_n=0)
    # 6 blocks allocated, 3 blocks and 10 tokens committed.
    request = api.add_request(1, blocks=6, committed_tokens=3 * TOKENS_PER_BLOCK + 10)
    policy.on_step_end([request])
    assert api.blocks_in(1, "gpu.lo") == [0, 1, 2]


def test_rewind_tail_is_kept_on_top_of_last_n():
    policy, api = make_policy(FakeLevelApi(rewind_tail_tokens=70), last_n=64)
    assert policy.keep_last == 134
    request = api.add_request(1, blocks=10)
    policy.on_step_end([request])
    # 640 committed tokens, the last 134 stay: blocks from token 506 on, i.e. block 7 on.
    assert api.blocks_in(1, "gpu.lo") == [2, 3, 4, 5, 6]


def test_requests_that_are_not_running_are_skipped():
    policy, api = make_policy()
    request = api.add_request(1, blocks=20)
    api.end(1)
    policy.on_step_end([request])
    assert api.calls == []


# ---------------------------------------------------------------------------------------------
# Pages several running requests hold
# ---------------------------------------------------------------------------------------------


def test_a_shared_prefix_moves_for_both_holders_in_one_transfer():
    policy, api = make_policy()
    first = api.add_request(1, blocks=20)
    policy.on_step_end([first])
    assert api.blocks_in(1, "gpu.lo") == list(range(2, 18))
    # A second request reuses the 20 blocks while the first still runs, and adds 6 of its own.
    second = api.add_request(2, blocks=26, share=1, shared_blocks=20)
    api.calls.clear()
    policy.on_step_end([second])
    # Its own transfer: blocks 18 and 19 are held by request 1 too (in its kept tail), 20..23 are its own.
    # Request 1 wants none of its blocks moved, so no second transfer is made for the two of them.
    assert api.calls == [({2: [18, 19, 20, 21, 22, 23]}, "gpu.lo")]
    assert api.blocks_in(2, "gpu.hi") == [0, 1, 18, 19, 24, 25]
    assert policy.stats()["left_behind_blocks"] == 2 and policy.stats()["left_behind_requests"] == 1
    # Request 1 generates past them: its own transfer finds them held by request 2, and one transfer that
    # names the blocks for both moves them for both. Request 2 is not in that step.
    api.grow(1, 2)
    api.calls.clear()
    policy.on_step_end([first])
    assert api.calls == [({1: [18, 19]}, "gpu.lo"), ({1: [18, 19], 2: [18, 19]}, "gpu.lo")]
    assert api.blocks_in(1, "gpu.hi") == [0, 1, 20, 21] and api.blocks_in(2, "gpu.hi") == [0, 1, 24, 25]
    assert policy.stats()["left_behind_blocks"] == 0 and policy.stats()["retry_calls"] == 0


def test_a_block_left_behind_is_retried_after_a_release():
    policy, api = make_policy()
    first = api.add_request(1, blocks=20)
    policy.on_step_end([first])
    second = api.add_request(2, blocks=24, share=1, shared_blocks=20)
    policy.on_step_end([second])
    assert api.blocks_in(2, "gpu.hi") == [0, 1, 18, 19, 22, 23]
    calls = len(api.calls)
    # Nothing changes: no transfer for 255 steps.
    for _ in range(100):
        policy.on_step_end([second])
    assert len(api.calls) == calls
    # Request 1 ends and gives its locks up: the next step of request 2 moves the two blocks, as a retry.
    api.end(1)
    policy.on_request_finish(first)
    policy.on_locks_released(1, "closed")
    policy.on_step_end([second])
    assert api.calls[-1] == ({2: [18, 19]}, "gpu.lo")
    assert api.blocks_in(2, "gpu.hi") == [0, 1, 22, 23]
    assert policy.stats()["retry_calls"] == 1 and policy.stats()["pages_moved_on_retry"] == 2
    assert policy.stats()["left_behind_blocks"] == 0


def test_a_block_left_behind_is_looked_at_again_after_256_steps():
    policy, api = make_policy()
    first = api.add_request(1, blocks=20)
    policy.on_step_end([first])
    second = api.add_request(2, blocks=24, share=1, shared_blocks=20)
    policy.on_step_end([second])
    api.end(1)  # ended without the policy being told
    calls = len(api.calls)
    for _ in range(255):
        policy.on_step_end([second])
    assert len(api.calls) == calls
    policy.on_step_end([second])
    assert len(api.calls) == calls + 1 and api.blocks_in(2, "gpu.hi") == [0, 1, 22, 23]


def test_blocks_a_resume_left_in_gpu_hi_are_counted_and_tried_again():
    policy, api = make_policy()
    request = api.add_request(1, blocks=20)
    policy.on_step_end([request])
    # The request was suspended and came back; gpu.lo had no room, so four of its blocks were decoded into gpu.hi.
    for block in (4, 5, 6, 7):
        api.level[api.pages[1][block]] = "gpu.hi"
    calls = len(api.calls)
    policy.on_request_resumed(1)
    assert len(api.calls) == calls  # a note: nothing moves in it
    assert policy.stats()["left_behind_blocks"] == 4 and policy.stats()["left_behind_requests"] == 1
    policy.on_step_end([request])
    assert api.calls[-1] == ({1: [4, 5, 6, 7]}, "gpu.lo") and api.blocks_in(1, "gpu.lo") == list(range(2, 18))
    assert policy.stats()["left_behind_blocks"] == 0 and policy.stats()["pages_moved_on_retry"] == 4


# ---------------------------------------------------------------------------------------------
# gpu.lo is full
# ---------------------------------------------------------------------------------------------


def test_what_does_not_fit_stays_and_is_retried_with_a_growing_pause():
    policy, api = make_policy()
    api.room = 10
    request = api.add_request(1, blocks=20)
    policy.on_step_end([request])
    # 16 blocks are asked, gpu.lo takes 10: the first 10 move, 6 stay (nothing waits for them).
    assert api.blocks_in(1, "gpu.lo") == list(range(2, 12)) and policy.stats()["left_behind_blocks"] == 6
    tries = []
    for step in range(1, 200):
        before = len(api.calls)
        policy.on_step_end([request])
        if len(api.calls) > before:
            tries.append(step)
    # First after 2 steps, then the pause doubles up to 64 steps.
    assert tries == [2, 6, 14, 30, 62, 126, 190]
    assert policy.stats()["retry_calls"] == 7 and policy.stats()["pages_moved_on_retry"] == 0
    # Room appears: the next try moves everything.
    api.room = 100
    for _ in range(64):
        policy.on_step_end([request])
    assert api.blocks_in(1, "gpu.lo") == list(range(2, 18))
    assert policy.stats()["left_behind_blocks"] == 0 and policy.stats()["pages_moved_on_retry"] == 6


def test_a_new_block_is_asked_at_once_although_older_ones_wait_for_room():
    policy, api = make_policy()
    api.room = 0
    request = api.add_request(1, blocks=20)
    policy.on_step_end([request])
    api.room = 100
    api.grow(1)
    policy.on_step_end([request])  # a new block became movable: not a retry, no pause
    assert api.blocks_in(1, "gpu.lo") == list(range(2, 19))
    assert policy.stats()["retry_calls"] == 0


# ---------------------------------------------------------------------------------------------
# State and configuration
# ---------------------------------------------------------------------------------------------


def test_forget_request_clears_state():
    policy, api = make_policy()
    api.room = 0
    request = api.add_request(1, blocks=20)
    policy.on_step_end([request])
    assert policy._covered_end == {1: 18} and 1 in policy._left_behind
    policy.on_request_finish(request)
    assert not policy._covered_end and not policy._left_behind
    assert policy.stats()["left_behind_blocks"] == 0


def test_requests_are_independent():
    policy, api = make_policy()
    one = api.add_request(1, blocks=20)
    two = api.add_request(2, blocks=8)
    policy.on_step_end([one, two])
    assert api.blocks_in(1, "gpu.lo") == list(range(2, 18)) and api.blocks_in(2, "gpu.lo") == [2, 3, 4, 5]
    assert [sorted(call[0]) for call in api.calls] == [[1], [2]]  # nothing shared: one transfer each


def test_policy_configuration_checks():
    with pytest.raises(ValueError, match="must not change the physical KV length"):
        FirstLastNPolicy(first_last_n_config(changes_physical_kv_length=True))
    policy = FirstLastNPolicy(first_last_n_config(), pretrained_config="cfg", model_engine="engine")
    # Both of main's capability flags: the object is handed to the KV cache manager as its codec provider
    # (it carries the family's codec, none here) AND registered as the executor's compression manager.
    assert policy.uses_iteration_lifecycle and policy.provides_cold_page_codec
    assert policy.is_level_method and policy.codec_provider is None and not policy.executor_driven
    assert (policy.pretrained_config, policy.model_engine) == ("cfg", "engine")
    assert isinstance(policy, KvLevelPolicy) and policy.kv is None
    # The window is the policy's own: it declares the level and the matrix entry it works on.
    assert FirstLastNPolicy.requires_levels == ("gpu.lo",)
    assert FirstLastNPolicy.requires_transfers == (("gpu.hi", "gpu.lo"),)


def test_bind_checks_the_levels_and_the_matrix():
    policy = FirstLastNPolicy(first_last_n_config())
    with pytest.raises(ValueError) as error:
        policy.bind_level_api(FakeLevelApi(levels=("gpu.hi", "host.hi")))
    assert str(error.value) == (
        "level policy 'first_last_n' needs level(s) ['gpu.lo'], but level_mix built ['gpu.hi', 'host.hi']."
    )
    assert policy.kv is None

    # The pair must be an entry an algorithm may take: a user who forbids it cannot run the policy.
    for kind in ("forbidden", "pressure", "return"):
        with pytest.raises(ValueError) as error:
            policy.bind_level_api(FakeLevelApi(kinds={("gpu.hi", "gpu.lo"): kind}))
        assert str(error.value).startswith(
            "level policy 'first_last_n' moves blocks from gpu.hi to gpu.lo, but level_mix does not allow that "
            f"transfer: the transition matrix has it as {kind!r}"
        )
    for kind in ("algorithm", "both"):
        policy.bind_level_api(FakeLevelApi(kinds={("gpu.hi", "gpu.lo"): kind}))

    api = FakeLevelApi(levels=("gpu.hi", "gpu.lo", "host.hi", "host.lo"))
    policy.bind_level_api(api)
    assert policy.kv is api


# ---------------------------------------------------------------------------------------------
# The base class: one method per decision point, the defaults are the engine's own behaviour
# ---------------------------------------------------------------------------------------------


def base_config(name="none"):
    return SimpleNamespace(name=name, changes_physical_kv_length=False)


def test_the_base_class_requires_nothing_and_does_nothing():
    """The default body of every decision point moves nothing and asks nothing of the API: a manager driven
    by the base class is the engine without a policy. It binds to any level list, also one without a
    low-precision level."""
    assert KvLevelPolicy.requires_levels == () and KvLevelPolicy.requires_transfers == ()
    assert dict(KvLevelPolicy.transition_overrides) == {} and KvLevelPolicy.uses_block_counters == ()
    for levels in (("gpu.hi",), ("gpu.hi", "host.hi", "disk.hi"), ("gpu.hi", "gpu.lo", "host.lo")):
        api = FakeLevelApi(levels=levels)
        policy = KvLevelPolicy(base_config())
        policy.bind_level_api(api)
        request = api.add_request(1, blocks=20)

        class Forbidden:
            """Any use of the API after binding fails the test."""

            def __getattr__(self, name):
                raise AssertionError(f"the base class asked the level API for {name}")

        policy.kv = Forbidden()
        assert policy.on_admission(request, AdmissionInfo(prompt_tokens=1280)) is True
        assert policy.on_request_init(request) is None
        assert policy.on_request_resumed(request) is None
        assert policy.on_step_end([request], StepInfo(index=1, kind="context")) is None
        assert policy.on_blocks_committed(request, 0, 19) is None
        assert policy.on_generation_step_end(SimpleNamespace(generation_requests=[request])) is None
        assert policy.on_level_pressure(PressureEvent()) is None
        assert policy.on_request_suspended(request) is None
        assert policy.on_locks_released(1, "suspended") is None
        assert policy.on_request_finish(request) is None
        assert policy.stats() == {} and api.calls == []
        assert api.blocks_in(1, "gpu.hi") == list(range(20))


def test_base_class_reports_committed_blocks_to_a_subclass_that_listens():
    class Recorder(KvLevelPolicy):
        def __init__(self, config):
            super().__init__(config)
            self.reported = []

        def on_blocks_committed(self, request, first_block, last_block, **kwargs):
            self.reported.append((request.py_request_id, first_block, last_block))

    api = FakeLevelApi()
    policy = Recorder(base_config("recorder"))
    policy.bind_level_api(api)
    one = api.add_request(1, blocks=3)
    two = api.add_request(2, blocks=5, committed_tokens=0)
    policy.on_step_end([one, two])
    assert policy.reported == [(1, 0, 2)]
    policy.on_step_end([one, two])  # nothing new
    api.grow(1, 2)
    api.tokens[2] = 70  # one full block and a partial one
    policy.on_step_end([one, two])
    assert policy.reported == [(1, 0, 2), (1, 3, 4), (2, 0, 1)]
    policy.on_request_finish(one)
    assert 1 not in policy._reported_blocks and policy.stats() == {}


def test_a_policy_that_reads_a_block_counter_needs_one_registered():
    class Reader(KvLevelPolicy):
        uses_block_counters = ("selected",)

    with pytest.raises(ValueError, match="reads the block counter 'selected', but no attention reader"):
        Reader(base_config("reader")).bind_level_api(FakeLevelApi())
    api = FakeLevelApi()
    api.register_block_counter("selected", object())
    Reader(base_config("reader")).bind_level_api(api)


def test_the_opt_in_admission_policy_waits_for_room_in_gpu_lo():
    """Nothing waits by default (the base class answers True). A user who names this policy has a new request
    wait while gpu.lo cannot take the low-precision history it reuses and other requests read their pages there."""
    api = FakeLevelApi(levels=("gpu.hi", "gpu.lo", "host.hi", "host.lo"))
    slot = 100

    def levels(layer_group=None, free=0, evictable=0):
        from tensorrt_llm._torch.kv_cache_compression.level_policy import PoolGroupInfo

        return tuple(
            LevelInfo(
                name=name, index=index, hardware=name.split(".")[0], precision=name.split(".")[1],
                is_device=name.startswith("gpu"), read_in_place=name == "gpu.lo",
                quota_bytes=8 * slot, free_bytes=free * slot, evictable_bytes=evictable * slot,
                pool_groups=(PoolGroupInfo(0, (0,), slot, 8, free, evictable),),
            )
            for index, name in enumerate(api.names)
        )

    policy = WaitForLowGpuRoomPolicy(base_config("wait_for_gpu_lo_room"))
    policy.bind_level_api(api)
    request = api.add_request(1, blocks=4)
    reuse = AdmissionInfo(prompt_tokens=640, reused_tokens_by_level={"host.lo": 5 * TOKENS_PER_BLOCK, "host.hi": 640})
    api.levels = lambda layer_group=None: levels(free=2, evictable=1)
    assert policy.on_admission(request, reuse) is False  # 5 blocks, room for 3, 5 locked by others
    assert policy.on_admission(request, AdmissionInfo(640, {"host.hi": 640})) is True  # high pages return to gpu.hi
    assert policy.on_admission(request, AdmissionInfo(640, {"gpu.lo": 640})) is True  # already where they are read
    api.levels = lambda layer_group=None: levels(free=3, evictable=2)
    assert policy.on_admission(request, reuse) is True
    api.levels = lambda layer_group=None: levels(free=0, evictable=8)
    assert policy.on_admission(request, reuse) is True  # nothing is locked there: waiting would not help
    assert policy.stats() == {"admission_waited_requests": 1, "admission_wait_passes": 1}
    with pytest.raises(ValueError, match=r"needs level\(s\) \['gpu.lo'\]"):
        WaitForLowGpuRoomPolicy(base_config("wait")).bind_level_api(FakeLevelApi(levels=("gpu.hi", "host.lo")))


# ---------------------------------------------------------------------------------------------
# The registry: a policy from outside is one class and one call
# ---------------------------------------------------------------------------------------------


def test_create_level_policy():
    assert create_level_policy(SimpleNamespace(name="none")) is None
    policy = create_level_policy(
        first_last_n_config(first_n=256), pretrained_config="cfg", model_engine="engine"
    )
    assert type(policy) is FirstLastNPolicy
    assert (policy.first_n, policy.pretrained_config, policy.model_engine) == (256, "cfg", "engine")
    # The manager hands every factory what it knows of the selection; this policy does not use it.
    assert type(create_level_policy(first_last_n_config(), selection_source=object())) is FirstLastNPolicy
    built_in = ["first_last_n", "least_recently_selected", "none", "wait_for_gpu_lo_room"]
    assert level_policy.registered_level_policies() == built_in
    assert level_policy_class("none") is KvLevelPolicy and level_policy_class("first_last_n") is FirstLastNPolicy
    with pytest.raises(ValueError) as error:
        create_level_policy(SimpleNamespace(name="newest_first"))
    assert str(error.value) == (
        "level_mix.policy names 'newest_first', which is not a registered level policy; registered: "
        f"{built_in}."
    )


def test_register_level_policy():
    """What the compression layer does to add an algorithm: subclass, declare, register under a name."""

    class NewestFirst(KvLevelPolicy):
        requires_levels = ("gpu.lo",)
        requires_transfers = (("gpu.hi", "gpu.lo"),)
        # The policy asks for one more matrix entry: it wants to send blocks straight to the host too.
        transition_overrides = {("gpu.hi", "host.lo"): "algorithm"}

        def __init__(self, config, *, selection_source=None, **kwargs):
            super().__init__(config, **kwargs)
            self.params = dict(config.params)

    register_level_policy("newest_first", NewestFirst)
    try:
        # The configuration names a registered policy with name "registered" and its key.
        config = SimpleNamespace(
            name="registered", key="newest_first", params={"depth": 3}, changes_physical_kv_length=False
        )
        assert level_policy.level_policy_name(config) == "newest_first"
        policy = create_level_policy(config)
        assert type(policy) is NewestFirst and policy.params == {"depth": 3}
        assert level_policy_class("newest_first") is NewestFirst
        assert level_policy_transitions(config) == {("gpu.hi", "host.lo"): "algorithm"}
        assert level_policy_transitions(None) == {} and level_policy_transitions(first_last_n_config()) == {}
        with pytest.raises(ValueError, match="'newest_first' is already registered"):
            register_level_policy("newest_first", NewestFirst)
    finally:
        unregister_level_policy("newest_first")
    assert "newest_first" not in level_policy.registered_level_policies()


# ---------------------------------------------------------------------------------------------
# A worked example: a policy that decides from page information
# ---------------------------------------------------------------------------------------------


class ColdestBlocksPolicy(KvLevelPolicy):
    """Demote the blocks sparse attention selected least often; promote a block again when it is selected
    often again (only where the transition matrix lets an algorithm move a page back up).

    Everything it knows comes from the level API: where each block of a request is (``blocks``), how often
    each was selected (``block_counters``), and which pairs it may move pages along (``transfer_allowed``).
    """

    requires_levels = ("gpu.lo",)
    requires_transfers = (("gpu.hi", "gpu.lo"),)
    uses_block_counters = ("selected",)

    def __init__(self, config, *, selection_source=None, **kwargs):
        super().__init__(config, **kwargs)
        self.keep_hot = int(config.params.get("keep_hot", 4))  # blocks per request that stay in gpu.hi
        self.promoted = self.demoted = 0

    def on_step_end(self, requests, step=None, **kwargs):
        for request in requests:
            info = self.kv.blocks(request)
            heat = self.kv.block_counters(request, "selected")
            movable = np.flatnonzero(info.full)
            order = movable[np.argsort(heat[movable], kind="stable")]  # coldest first
            cold, hot = order[: max(0, order.size - self.keep_hot)], order[max(0, order.size - self.keep_hot) :]
            down = sorted(int(block) for block in cold if info.level[block] == 0)
            if down:
                answers = self.kv.transfer({request.py_request_id: down}, "gpu.lo")[request.py_request_id]
                self.demoted += answers.count(MOVED)
            up = sorted(int(block) for block in hot if info.level[block] == 1)
            if up and self.kv.transfer_allowed("gpu.lo", "gpu.hi"):
                answers = self.kv.transfer({request.py_request_id: up}, "gpu.hi")[request.py_request_id]
                self.promoted += answers.count(MOVED)


def example_config(**params):
    return SimpleNamespace(name="registered", key="coldest_blocks", params=params, changes_physical_kv_length=False)


def test_an_example_policy_decides_from_page_information():
    register_level_policy("coldest_blocks", ColdestBlocksPolicy)
    try:
        api = FakeLevelApi()
        api.counters["selected"] = {}
        policy = create_level_policy(example_config(keep_hot=4))
        policy.bind_level_api(api)
        request = api.add_request(1, blocks=10)
        # Blocks 3, 5, 7, 9 are selected most.
        api.counters["selected"][1] = [1, 0, 2, 50, 3, 60, 4, 70, 5, 80]
        policy.on_step_end([request], StepInfo(index=1, kind="generation"))
        assert api.blocks_in(1, "gpu.hi") == [3, 5, 7, 9] and policy.demoted == 6
        assert api.calls == [({1: [0, 1, 2, 4, 6, 8]}, "gpu.lo")]
        # Block 0 becomes the most selected: it should be hot again, block 3 cold. Moving a low-precision page
        # back up is not an entry an algorithm may take (it would be quantized twice), so only the demotion
        # happens and the policy does not even ask.
        api.counters["selected"][1] = [99, 0, 2, 5, 3, 60, 4, 70, 5, 80]
        policy.on_step_end([request], StepInfo(index=2, kind="generation"))
        assert api.blocks_in(1, "gpu.hi") == [5, 7, 9] and api.calls[-1] == ({1: [3]}, "gpu.lo")
        assert policy.promoted == 0

        # With a matrix that gives gpu.lo -> gpu.hi to algorithms (the reverse direction, once the native
        # transfer has it and the user allows it), the same class promotes: no change of the policy.
        api = FakeLevelApi(kinds={("gpu.lo", "gpu.hi"): "algorithm"})
        api.counters["selected"] = {1: [1, 0, 2, 50, 3, 60, 4, 70, 5, 80]}
        policy = create_level_policy(example_config(keep_hot=4))
        policy.bind_level_api(api)
        request = api.add_request(1, blocks=10)
        policy.on_step_end([request], StepInfo(index=1, kind="generation"))
        api.counters["selected"][1] = [99, 0, 2, 5, 3, 60, 4, 70, 5, 80]
        policy.on_step_end([request], StepInfo(index=2, kind="generation"))
        assert api.blocks_in(1, "gpu.hi") == [0, 5, 7, 9] and policy.promoted == 1
        assert api.calls[-2:] == [({1: [3]}, "gpu.lo"), ({1: [0]}, "gpu.hi")]
    finally:
        unregister_level_policy("coldest_blocks")

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""TLLM_EXECUTOR_GC_ALIGNED (gc_aligned.py): every lockstep rank collects at the same iterations, only in the gap where
its executor waits for the previous step's GPU, and the garbage of threads that no longer trigger a collection is
bounded (the guard's full collection, the idle thread)."""

import os
import re

import pytest

from tensorrt_llm._torch.pyexecutor import gc_aligned as ga

pytestmark = pytest.mark.cpu_only


class FakeGC:
    def __init__(self):
        self.calls = []
        self.count = [0, 0, 0]

    def collect(self, gen=2):
        self.calls.append(("collect", gen))
        self.count = [0, 0, 0]
        return 0

    def freeze(self):
        self.calls.append(("freeze",))

    def disable(self):
        self.calls.append(("disable",))

    def get_count(self):
        return tuple(self.count)

    def collected(self):
        return [c[1] for c in self.calls if c[0] == "collect"]


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def rank(**kw):
    opts = dict(ga.DEFAULTS, **kw)
    gc, clock, rss = FakeGC(), Clock(), {"b": 10 << 30}
    a = ga.GcAligned(**opts, gc_module=gc, clock=clock, rss=lambda: rss["b"], start_thread=False)
    a.start()
    return a, gc, clock, rss


def test_off_unless_the_switch_is_1_and_the_knobs_come_from_the_environment():
    assert ga.options_from_env({}) is None and ga.options_from_env({ga.GC_ALIGNED_ENV: "0"}) is None
    with pytest.raises(ValueError):
        ga.options_from_env({ga.GC_ALIGNED_ENV: "yes"})
    env = {
        ga.GC_ALIGNED_ENV: "1",
        ga.GC_ALIGNED_KNOBS["gen1_every"]: "20",
        ga.GC_ALIGNED_KNOBS["rss_gib"]: "2.5",
    }
    opts = ga.options_from_env(env)
    assert (
        opts["gen1_every"] == 20
        and opts["rss_gib"] == 2.5
        and opts["gen2_every"] == ga.DEFAULTS["gen2_every"]
    )
    with pytest.raises(ValueError):
        ga.options_from_env({ga.GC_ALIGNED_ENV: "1", ga.GC_ALIGNED_KNOBS["max_defer"]: "0"})
    assert ga.GcAligned.from_env({}) is None


def test_the_end_of_warmup_collects_freezes_and_disables_once():
    a, gc, _, _ = rank()
    assert gc.calls == [("collect", 2), ("freeze",), ("disable",)]
    a.start()
    assert len(gc.calls) == 3


def test_every_rank_collects_the_same_generation_at_the_same_iteration():
    """Two ranks of a lockstep group, the same iteration numbers, every step a gap: the same collections, generation 0
    every iteration, 1 every gen1_every, 2 every gen2_every."""
    ranks = [rank(gen1_every=10, gen2_every=100) for _ in range(2)]
    seqs = []
    for a, gc, _, _ in ranks:
        seq = [a.in_gap(it, lambda: True) for it in range(1, 301)]
        seqs.append(seq)
        assert a.counts["gen2"] == 3 and a.counts["gen1"] == 27 and a.counts["gen0"] == 270
    assert seqs[0] == seqs[1]
    assert seqs[0][99] == 2 and seqs[0][9] == 1 and seqs[0][0] == 0


def test_a_collection_runs_only_in_the_gap_a_due_one_waits_for_the_next_and_at_most_max_defer():
    """No gap (the previous step's GPU already done): nothing collected, the due generation kept for the next gap; after
    max_defer such iterations it runs anyway, counted forced_no_gap."""
    a, gc, _, _ = rank(gen1_every=10, gen2_every=1000, max_defer=3)
    base = len(gc.collected())
    assert a.in_gap(10, lambda: False) is None and a.counts["deferred"] == 1  # a gen1 due, no gap
    assert len(gc.collected()) == base
    assert a.in_gap(11, lambda: True) == 1  # the next gap collects what was due
    for it in (12, 13, 14):
        assert a.in_gap(it, lambda: False) is None
    assert a.in_gap(15, lambda: False) == 0 and a.counts["forced_no_gap"] == 1  # max_defer reached
    assert a.counts["deferred"] == 4


def test_an_event_that_cannot_say_counts_as_no_gap():
    a, gc, _, _ = rank(max_defer=1)

    def broken():
        raise RuntimeError("no event")

    assert a.in_gap(1, broken) is None and a.counts["deferred"] == 1


def test_the_guard_makes_the_next_gap_a_full_collection_on_count_or_rss():
    a, gc, _, rss = rank(max_count=1000, rss_gib=1.0, gen1_every=10, gen2_every=1000)
    gc.count = [
        5000,
        0,
        0,
    ]  # the background threads allocated past max_count since the last collection
    assert a.in_gap(1, lambda: True) == 2 and a.counts["guard_gen2"] == 1
    rss["b"] += 2 << 30  # the process grew past its warmup level + rss_gib
    assert a.in_gap(2, lambda: False) is None  # (no gap: the full one is still due, never dropped)
    assert a.in_gap(3, lambda: True) == 2 and a.counts["guard_gen2"] == 2
    rss["b"] -= 2 << 30
    assert a.in_gap(4, lambda: True) == 0


def test_a_quiet_executor_has_the_guard_thread_collect_generation_0():
    a, gc, clock, _ = rank(idle_s=30.0)
    clock.t = 10.0
    assert not a.idle_tick()
    clock.t = 31.0
    assert a.idle_tick() and a.counts["idle_collects"] == 1 and gc.collected()[-1] == 0
    assert not a.idle_tick()  # the clock of the last collection moved
    a.in_gap(1, lambda: True)
    clock.t = 50.0
    assert not a.idle_tick()


def test_the_executor_collects_before_it_waits_for_the_previous_steps_event():
    """The hook sits in the overlap loop between the forward's launch and the wait on the previous step's sampler
    event (the gap), and the end of warmup starts it."""
    path = os.path.join(os.path.dirname(ga.__file__), "py_executor.py")
    src = open(path).read()
    hook = src.index("gca.in_gap(self.iter_counter")
    launch = src.rindex('ht.mark("forward")', 0, hook)
    wait = src.index("prev_event.synchronize()", hook)
    assert launch < hook < wait
    assert re.search(r"GcAligned\.from_env\(\)", src) and "self._gc_aligned.start()" in src

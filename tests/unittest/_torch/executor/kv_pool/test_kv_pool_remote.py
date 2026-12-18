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
"""kv_pool/remote.py on CPU: the batched copier over a stream that runs its copies only when an event after them is
waited for (any host write into bytes a queued copy still reads or writes is a violation, I3), with the ablations
that must fail; the in-flight bound, the drain on an error part way (one nothing shows done completes nothing, I11),
the token buckets, the background importer of other machines' arenas, and the copies of a window page whose regions
straddle two grain runs."""

__extra_import_path__ = ["."]

import ctypes
import threading
from types import SimpleNamespace

import pytest
from dataplane_fakes import (
    FakeClock,
    FakeCudart,
    FakeCuMemDriver,
    StreamOrderedCopies,
    load_kv_pool,
)

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side as kc  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import gen_side as kg  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import remote as kr  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool.protocol import GRAIN_BYTES, Grains  # noqa: E402

PAGE = 4096
BATCH = 32
SEG = 4 << 20


class Buf:
    """Host bytes standing for device pages or a host region; writes and reads go through the stream's checks."""

    def __init__(self, nbytes: int):
        self._buf = (ctypes.c_ubyte * nbytes)()
        self.base = ctypes.addressof(self._buf)

    def page(self, i: int) -> int:
        return self.base + i * PAGE

    def write(self, offset: int, data: bytes, stream: StreamOrderedCopies) -> None:
        stream.host_write(self.base + offset, len(data))
        ctypes.memmove(self.base + offset, data, len(data))

    def read(self, offset: int, nbytes: int, stream: StreamOrderedCopies = None) -> bytes:
        if stream is not None:
            stream.host_read(self.base + offset, nbytes)
        return ctypes.string_at(self.base + offset, nbytes)


def copier(stream: StreamOrderedCopies, **kw) -> kr.BatchCopier:
    return kr.BatchCopier(7, engine=stream, events=stream, **kw)


def one_batch(dst: Buf, src: Buf, first_dst: int = 0):
    return (
        [dst.page(first_dst + k) for k in range(BATCH)],
        [src.page(k) for k in range(BATCH)],
        [PAGE] * BATCH,
    )


def test_copies_go_in_batches_of_whole_pages_with_an_event_after_each():
    st = StreamOrderedCopies()
    c = copier(st, batch_pages=BATCH, max_inflight=100)
    src, dst = Buf(100 * PAGE), Buf(100 * PAGE)
    ctypes.memmove(src.base, bytes(range(256)) * (100 * PAGE // 256), 100 * PAGE)
    half = PAGE // 2
    dsts = [dst.page(p) + h * half for p in range(100) for h in range(2)]  # two regions per page
    srcs = [src.page(p) + h * half for p in range(100) for h in range(2)]
    t = c.submit(dsts, srcs, [half] * 200, page_ends=[2 * (p + 1) for p in range(100)])
    assert (
        st.batch_sizes == [64, 64, 64, 8]
        and t.batches == 4
        and t.pages == 100
        and t.nbytes == 100 * PAGE
    )
    assert not c.done(t) and c.pending() == 4  # nothing ran yet
    c.wait(t)
    assert (
        t.done
        and c.pending() == 0
        and st.pending == []
        and dst.read(0, 100 * PAGE) == src.read(0, 100 * PAGE)
    )
    assert (
        c.stats["batches"] == 4 and c.stats["copies"] == 200 and c.stats["paths"] == {"batched": 4}
    )
    with pytest.raises(ValueError):
        kr.BatchCopier(7, engine=st, events=st, batch_pages=kr.MIN_BATCH_PAGES - 1)
    with pytest.raises(ValueError):
        c.submit([1, 2], [3, 4], [5, 6], page_ends=[2, 2])
    empty = c.submit([], [], [])
    assert empty.done and empty.batches == 0


@pytest.mark.parametrize("guarded", [True, False])
def test_a_reused_staging_region_is_rewritten_only_after_the_copies_reading_it_ran(
    guarded, monkeypatch
):
    """One staging region, five rounds: stage (CPU), copy out (queued), give the region back. The pool's release
    waits for the copies still reading it. Without that wait (the ablation) the CPU rewrites bytes queued copies
    have yet to read, and the first pages get a later round's bytes -- finite, wrong, invisible to a NaN scan."""
    st = StreamOrderedCopies()
    c = copier(st, batch_pages=BATCH)
    staging, dst = Buf(BATCH * PAGE), Buf(5 * BATCH * PAGE)
    pool = kr.RegionPool([(staging.base, BATCH * PAGE)], [c])
    if not guarded:
        monkeypatch.setattr(c, "guard", lambda address, nbytes: 0)
    for i in range(5):
        region = pool.take(timeout=0)
        assert region is not None and pool.take(timeout=0) is None
        staging.write(0, bytes([i + 1]) * (BATCH * PAGE), st)
        c.submit(*one_batch(dst, staging, first_dst=i * BATCH))
        pool.release(region)
    c.drain()
    rounds_ok = [
        dst.read(i * BATCH * PAGE, BATCH * PAGE) == bytes([i + 1]) * (BATCH * PAGE)
        for i in range(5)
    ]
    if guarded:
        assert st.violations == [] and all(rounds_ok)
    else:
        assert st.violations and not all(rounds_ok)


@pytest.mark.parametrize("gated", [True, False])
def test_a_check_area_is_read_only_after_the_copy_into_it_ran(gated):
    """A read-back: device pages -> the check area, then the mover hashes the check area. Told from `then` (after
    the copy ran), it sees the pages' bytes; told right after the submit (the ablation), it reads the area before
    the copy wrote it."""
    st = StreamOrderedCopies()
    c = copier(st)
    pages, check = Buf(BATCH * PAGE), Buf(BATCH * PAGE)
    want = bytes([0x5A]) * (BATCH * PAGE)
    ctypes.memmove(pages.base, want, len(want))
    seen = []

    def tell_mover(ticket=None):
        seen.append(check.read(0, BATCH * PAGE, st))

    t = c.submit(*one_batch(check, pages), then=tell_mover if gated else None)
    if gated:
        assert seen == []  # not before the copy ran
        c.wait(t)
        assert seen == [want] and st.violations == []
    else:
        tell_mover()
        c.wait(t)
        assert st.violations and seen[0] != want


def test_at_most_max_inflight_batches_are_queued_on_the_stream():
    st = StreamOrderedCopies()
    c = copier(st, batch_pages=BATCH, max_inflight=2)
    src, dst = Buf(10 * BATCH * PAGE), Buf(10 * BATCH * PAGE)
    n = 10 * BATCH
    t = c.submit([dst.page(k) for k in range(n)], [src.page(k) for k in range(n)], [PAGE] * n)
    assert (
        st.calls == 10 and max(st.pending_at_call) == BATCH
    )  # one batch queued when the next one is issued
    assert c.stats["inflight_waits"] == 8 and c.pending() == 2
    c.wait(t)
    assert st.pending == []


def test_a_callback_may_submit_on_the_same_copier_even_from_inside_a_submit():
    """A load's `then` issues its read-back on the same stream. With max_inflight 1 the next submit waits for the
    load's batch, so the callback runs on the submitting thread: it must not deadlock."""
    st = StreamOrderedCopies()
    c = copier(st, max_inflight=1)
    host, pages, check, sink = (
        Buf(BATCH * PAGE),
        Buf(BATCH * PAGE),
        Buf(BATCH * PAGE),
        Buf(BATCH * PAGE),
    )
    ctypes.memmove(host.base, b"\x42" * (BATCH * PAGE), BATCH * PAGE)
    readbacks = []

    def read_back(ticket):
        readbacks.append(c.submit(*one_batch(check, pages)))

    c.submit(*one_batch(pages, host), then=read_back)
    other = c.submit(*one_batch(sink, host))  # waits for the load's batch: read_back runs in here
    assert len(readbacks) == 1
    c.wait(readbacks[0])
    c.wait(other)
    assert check.read(0, BATCH * PAGE) == sink.read(0, BATCH * PAGE) == b"\x42" * (BATCH * PAGE)
    assert st.violations == []


def test_a_submit_that_fails_part_way_leaves_nothing_queued_and_runs_no_callback():
    st = StreamOrderedCopies(fail_on_call=3)
    c = copier(st, batch_pages=BATCH, max_inflight=100)
    src, dst = Buf(4 * BATCH * PAGE), Buf(4 * BATCH * PAGE)
    ctypes.memmove(src.base, b"\x11" * (4 * BATCH * PAGE), 4 * BATCH * PAGE)
    called = []
    n = 4 * BATCH
    with pytest.raises(RuntimeError, match="injected"):
        c.submit(
            [dst.page(k) for k in range(n)],
            [src.page(k) for k in range(n)],
            [PAGE] * n,
            then=called.append,
        )
    assert st.pending == [] and c.pending() == 0 and called == []  # drained before it raised
    assert dst.read(0, 2 * BATCH * PAGE) == b"\x11" * (2 * BATCH * PAGE)  # what was issued has run
    assert c.stats["errors"] == 1
    t = c.submit(*one_batch(dst, src))  # the copier stays usable
    c.wait(t)
    assert t.done and not t.error


class NoEventStream(StreamOrderedCopies):
    """StreamOrderedCopies whose `record` raises while `broken`: a stream that takes no event (a context gone bad, an
    event that cannot be made). Like StreamOrderedCopies it has no `synchronize` unless a test gives it one."""

    broken = False

    def record(self, stream):
        if self.broken:
            raise RuntimeError("cudaEventRecord failed: injected")
        return super().record(stream)


def fail_after_an_open_ticket(st: NoEventStream, c: kr.BatchCopier):
    """Ticket `a` queued and not run; then the stream takes no event, and a second submit fails once its copies are
    queued. Returns a, the callbacks run, and the buffers (src, a's destination, the failed submit's)."""
    src, dst_a, dst_b = Buf(BATCH * PAGE), Buf(BATCH * PAGE), Buf(BATCH * PAGE)
    ctypes.memmove(src.base, b"\x5a" * (BATCH * PAGE), BATCH * PAGE)
    called = []
    a = c.submit(*one_batch(dst_a, src), then=called.append)
    st.broken = True
    with pytest.raises(
        RuntimeError, match="cudaEventRecord failed: injected"
    ):  # its own error, whatever the drain
        c.submit(*one_batch(dst_b, src), then=called.append)
    return a, called, (src, dst_a, dst_b)


@pytest.mark.parametrize("shown_only", [True, False])
def test_a_drain_nothing_shows_done_completes_no_open_batch(shown_only, monkeypatch):
    """A submit fails part way on a stream that takes no event, its engine without `synchronize`: nothing shows the
    stream drained, so nothing open counts as run (I11) -- the ticket queued before it stays not done, its callback
    not run, the failed submit's queued copies stay guarded (the CPU may not touch their bytes). Once the stream
    takes events again, a drain shows them all run, in stream order. Ablated (every drain counts as shown, as the
    earlier code had it), the earlier ticket is done and its callback ran before any of its copies did -- a premature
    "copied" -- and `guard` lets the CPU into bytes a queued copy still writes."""
    if not shown_only:
        monkeypatch.setattr(kr.BatchCopier, "_not_drained", lambda self: None)
    st = NoEventStream()
    c = copier(st, batch_pages=BATCH, max_inflight=100)
    assert getattr(st, "synchronize", None) is None
    a, called, (src, dst_a, dst_b) = fail_after_an_open_ticket(st, c)
    zeros, copied = bytes(BATCH * PAGE), b"\x5a" * (BATCH * PAGE)
    if not shown_only:
        assert a.done and called == [a] and dst_a.read(0, BATCH * PAGE) == zeros
        assert c.guard(dst_b.base, PAGE) == 0
        dst_b.write(0, b"\x01" * PAGE, st)
        assert st.violations
        return
    assert not a.done and not c.done(a) and called == [] and dst_a.read(0, BATCH * PAGE) == zeros
    assert c.pending() == 2 and c.stats["errors"] == c.stats["unconfirmed_drains"] == 1
    with pytest.raises(RuntimeError, match="cannot be shown run .*the engine has no synchronize"):
        c.guard(dst_b.base, PAGE)
    assert not a.done and called == [] and c.pending() == 2
    st.broken = False  # the stream takes events again
    assert c.guard(dst_b.base, PAGE) == 1  # an event after every queued copy, waited for
    assert a.done and called == [a] and c.pending() == 0 and st.pending == []
    assert dst_a.read(0, BATCH * PAGE) == dst_b.read(0, BATCH * PAGE) == copied
    dst_b.write(0, b"\x01" * PAGE, st)
    t = c.submit(*one_batch(dst_a, src))  # the copier stays usable
    c.wait(t)
    assert t.done and not t.error and st.violations == []


@pytest.mark.parametrize("sync", ["runs", "fails"])
def test_a_stream_that_takes_no_event_is_drained_through_the_engines_synchronize(sync):
    """The same failure with an engine that has `synchronize` (l1_peer CopyEngine, gen_side.DriverBatchCopy): one
    that runs the stream shows the drain -- the earlier ticket done, every byte copied, nothing open; one that fails
    shows nothing -- everything stays open, and the submit still raises its own error, not the synchronize's."""
    st = NoEventStream()

    def synchronize(stream):
        if sync == "fails":
            raise RuntimeError("cudaStreamSynchronize failed: injected 719")
        st.wait(len(st.issued))

    st.synchronize = synchronize
    c = copier(st, batch_pages=BATCH, max_inflight=100)
    a, called, (_src, dst_a, dst_b) = fail_after_an_open_ticket(st, c)
    if sync == "runs":
        assert a.done and called == [a] and c.pending() == 0 and st.pending == []
        assert (
            dst_a.read(0, BATCH * PAGE) == dst_b.read(0, BATCH * PAGE) == b"\x5a" * (BATCH * PAGE)
        )
        assert c.stats["unconfirmed_drains"] == 0
        return
    assert not a.done and called == [] and c.pending() == 2 and c.stats["unconfirmed_drains"] == 1
    with pytest.raises(
        RuntimeError, match="synchronize: RuntimeError: cudaStreamSynchronize failed"
    ):
        c.drain()
    assert not a.done and c.pending() == 2


def test_token_buckets_per_source_card_and_per_source_machine():
    clock = FakeClock()
    lim = kr.SourceLimits("m0", card_bps=25e9, machine_bps=60e9, burst_s=0.0, clock=clock)
    assert (
        lim.reserve(None, 10**9) == 0 and lim.reserve(("m0", 3), 10**9) == 0
    )  # this machine: never limited
    assert [lim.reserve(("m1", 0), 25 * 10**6) for _ in range(4)] == pytest.approx(
        [0, 0.001, 0.002, 0.003]
    )
    # three cards of one machine at once: the machine's 60 GB/s binds before any card's 25
    waits = [lim.reserve(("m2", card), 30 * 10**6) for _ in range(2) for card in range(3)]
    assert waits == pytest.approx([0, 0.0005, 0.001, 0.0015, 0.002, 0.0025])
    assert lim.stats["limited_bytes"] == 4 * 25 * 10**6 + 6 * 30 * 10**6 and lim.stats["waits"] == 8
    half = kr.SourceLimits(
        "m0", share=0.5, burst_s=0.0, clock=clock
    )  # this process's half of each budget
    assert [half.reserve(("m1", 0), 25 * 10**6) for _ in range(2)] == pytest.approx([0, 0.002])
    with pytest.raises(ValueError):
        kr.SourceLimits("m0", share=0)


def test_source_budgets_come_from_the_env_and_default_to_the_constants():
    """CARD_BPS_ENV / MACHINE_BPS_ENV: bytes per second, unset or empty the defaults; a value that is not a finite
    number above 0 raises instead of lifting a budget."""
    assert kr.source_bps({}) == (kr.CARD_BPS, kr.MACHINE_BPS) == (25e9, 60e9)
    assert kr.source_bps({kr.CARD_BPS_ENV: " ", kr.MACHINE_BPS_ENV: ""}) == (25e9, 60e9)
    assert kr.source_bps({kr.CARD_BPS_ENV: "48e9", kr.MACHINE_BPS_ENV: "100e9"}) == (48e9, 100e9)
    assert kr.source_bps({kr.MACHINE_BPS_ENV: "1.2e11"}) == (25e9, 1.2e11)
    assert (kr.CARD_BPS_ENV, kr.MACHINE_BPS_ENV) == (
        "TRTLLM_KV_POOL_CARD_BPS",
        "TRTLLM_KV_POOL_MACHINE_BPS",
    )
    for bad in ("48 GB/s", "0", "-1e9", "nan", "inf"):
        with pytest.raises(ValueError, match=kr.CARD_BPS_ENV):
            kr.source_bps({kr.CARD_BPS_ENV: bad})
        with pytest.raises(ValueError, match=kr.MACHINE_BPS_ENV):
            kr.source_bps({kr.MACHINE_BPS_ENV: bad})


def test_a_context_rank_reads_one_card_at_the_card_budget_times_its_share(monkeypatch):
    """The share rule a readout renders: a context rank's ReaderLimits (share 1 / its machine's 4 ranks) at the env's
    budgets drains copies from 1, 2 or 4 cards of one source machine at once at min(cards x CARD_BPS, MACHINE_BPS) / 4
    -- one load (its sources one submit after another) at the 1-card rate; without the env 6.25 / 12.5 / 15 GB/s."""

    def per_rank_rates(env):
        for name in (kr.CARD_BPS_ENV, kr.MACHINE_BPS_ENV):
            monkeypatch.delenv(name, raising=False)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        card_bps, machine_bps = kr.source_bps()
        lim = kc.ReaderLimits(
            "m0",
            card_bps=card_bps,
            machine_bps=machine_bps,
            share=0.25,
            burst_s=0.0,
            clock=FakeClock(),
        )
        rates = []
        for machine, cards in (("m1", (0,)), ("m2", (0, 1)), ("m4", (0, 1, 2, 3))):
            for _ in range(4):
                for card in cards:
                    lim.reserve((machine, card), 10**8)
            rates.append(
                4 * len(cards) * 10**8 / lim.reserve((machine, 0), 1)
            )  # when the last byte may go
        return rates

    assert per_rank_rates({}) == pytest.approx([6.25e9, 12.5e9, 15e9])
    assert kc.GEN_READ_BPS_ENV == "TRTLLM_KV_POOL_GEN_READ_BPS"
    assert kr.bps_from_env(kc.GEN_READ_BPS_ENV, kc.GEN_READ_BPS, {}) == 24e9
    assert per_rank_rates({kr.CARD_BPS_ENV: "48e9", kr.MACHINE_BPS_ENV: "100e9"}) == pytest.approx(
        [12e9, 24e9, 25e9]
    )
    assert per_rank_rates({kr.CARD_BPS_ENV: "100e9", kr.MACHINE_BPS_ENV: "100e9"}) == pytest.approx(
        [25e9] * 3
    )


def test_a_context_rank_reads_a_generation_machine_at_the_gen_read_budget_times_its_share(
    monkeypatch,
):
    """GEN_READ_BPS_ENV: a generation machine's arena (its export's machine_role "gen") is read at GEN_READ_BPS times
    the share (6 GB/s per rank of 4 by default) on every card of it at once; the env lifts it like the others, and a
    bad value raises."""

    def rate(env):
        monkeypatch.delenv(kc.GEN_READ_BPS_ENV, raising=False)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        lim = kc.ReaderLimits(
            "m0",
            gen_bps=kr.bps_from_env(kc.GEN_READ_BPS_ENV, kc.GEN_READ_BPS),
            card_bps=1e12,
            share=0.25,
            burst_s=0.0,
            clock=FakeClock(),
        )
        lim.note_exports({"g1": {"machine_role": "gen"}})
        for _ in range(4):
            for card in range(4):
                lim.reserve(("g1", card), 10**8)
        return 16 * 10**8 / lim.reserve(("g1", 0), 1)

    assert rate({}) == pytest.approx(6e9)
    assert rate({kc.GEN_READ_BPS_ENV: "100e9"}) == pytest.approx(25e9)
    with pytest.raises(ValueError, match=kc.GEN_READ_BPS_ENV):
        rate({kc.GEN_READ_BPS_ENV: "fast"})


def test_a_machine_with_a_budget_of_its_own_is_paced_at_it():
    """set_machine_bps: one machine's bucket at its own rate (times this process's share), made anew -- also one
    made at the default before -- while the other machines keep the default."""
    clock = FakeClock()
    lim = kr.SourceLimits(
        "m0", card_bps=1e12, machine_bps=10e9, share=0.5, burst_s=0.0, clock=clock
    )
    assert lim.reserve(("m1", 0), 10**6) == 0  # m1's bucket made at the default
    lim.set_machine_bps("m1", 2e9)
    assert [lim.reserve(("m1", 1), 10**6) for _ in range(2)] == pytest.approx(
        [0, 0.001]
    )  # 1 GB/s: 2 x 0.5
    assert [lim.reserve(("m2", 0), 10**6) for _ in range(2)] == pytest.approx(
        [0, 0.0002]
    )  # 5 GB/s: 10 x 0.5
    lim.set_machine_bps("m3", 4e9)  # before its first copy
    assert [lim.reserve(("m3", 1), 10**6) for _ in range(2)] == pytest.approx([0, 0.0005])
    assert lim.reserve(("m0", 0), 10**9) == 0  # this machine: never limited


def test_copies_of_a_remote_source_are_paced_batch_by_batch_and_local_ones_are_not():
    clock = FakeClock()
    st = StreamOrderedCopies()
    lim = kr.SourceLimits("m0", card_bps=1e9, machine_bps=10e9, burst_s=0.0, clock=clock)
    c = kr.BatchCopier(
        7, engine=st, events=st, limits=lim, batch_pages=BATCH, max_inflight=100, sleep=clock.sleep
    )
    src, dst = Buf(4 * BATCH * PAGE), Buf(4 * BATCH * PAGE)
    n = 4 * BATCH
    copies = ([dst.page(k) for k in range(n)], [src.page(k) for k in range(n)], [PAGE] * n)
    t = c.submit(*copies, source=("m1", 2))
    batch_s = BATCH * PAGE / 1e9
    assert clock.slept == pytest.approx([batch_s] * 3) and t.rate_wait_s == pytest.approx(
        3 * batch_s
    )
    local = c.submit(*copies, source=None)
    assert len(clock.slept) == 3 and local.rate_wait_s == 0
    c.drain()


def test_an_engine_that_takes_arrays_gets_each_batch_as_numpy_arrays():
    """No Python object per copy: an engine declaring `takes_arrays` gets the batch's int64 arrays as they are (the
    generation pre-copy's driver batch call); the default engine keeps getting lists."""
    import numpy as np

    class Recording(StreamOrderedCopies):
        def copy(self, dsts, srcs, sizes, stream):
            self.types = (type(dsts), type(srcs), type(sizes))
            return super().copy(dsts, srcs, sizes, stream)

    class Arrays(Recording):
        takes_arrays = True

    src, dst = Buf(BATCH * PAGE), Buf(BATCH * PAGE)
    for engine, want in ((Arrays(), np.ndarray), (Recording(), list)):
        c = kr.BatchCopier(7, engine=engine, events=engine, batch_pages=BATCH)
        src.write(0, bytes(range(256)) * (BATCH * PAGE // 256), engine)
        c.wait(c.submit(*one_batch(dst, src)))
        assert engine.types == (want, want, want) and dst.read(0, BATCH * PAGE) == src.read(
            0, BATCH * PAGE
        )


def test_the_default_engine_is_l1_peer_copy_engine():
    c = kr.BatchCopier(7, events=StreamOrderedCopies())
    assert type(c._engine).__name__ == "CopyEngine" and type(c._engine).__module__.endswith(
        "l1_peer.fabric"
    )


def test_region_pool_hands_out_free_regions_only():
    st = StreamOrderedCopies()
    c = copier(st)
    buf = Buf(2 * PAGE)
    pool = kr.RegionPool([(buf.base, PAGE), (buf.base + PAGE, PAGE)], [c])
    a, b = pool.take(timeout=0), pool.take(timeout=0)
    assert {a.index, b.index} == {0, 1} and pool.take(timeout=0) is None and pool.in_use() == 2
    pool.release(a)
    with pytest.raises(KeyError):
        pool.release(a)
    again = pool.take(timeout=0)
    assert (again.index, again.address, again.gen) == (a.index, a.address, a.gen + 1)


def test_a_region_is_released_and_held_only_under_the_reservation_it_was_taken_under():
    """Each take is a new reservation of its region (Region.gen): a holder of an older one neither frees it (KeyError:
    stale, the region stays out for its new holder) nor sees it held (`holds`) -- what a landing pad's reader checks
    before it uses a slice's bytes."""
    st = StreamOrderedCopies()
    pool = kr.RegionPool([(Buf(PAGE).base, PAGE)], [copier(st)])
    first = pool.take(timeout=0)
    assert first.gen == 1 and pool.holds(first)
    pool.release(first)
    assert not pool.holds(first)
    second = pool.take(timeout=0)
    assert (
        second.index == first.index
        and second.gen == 2
        and pool.holds(second)
        and not pool.holds(first)
    )
    with pytest.raises(KeyError, match="stale"):
        pool.release(first)
    assert pool.in_use() == 1 and pool.holds(second)
    pool.release(second)
    assert pool.in_use() == 0


def owner_arena(machine: str, drv: FakeCuMemDriver) -> ka.CuMemArena:
    return ka.CuMemArena.create(
        machine,
        {0: 2 * SEG, 1: SEG},
        devices_by_numa={0: [0, 1], 1: [2]},
        segment_bytes=SEG,
        driver=drv,
    )


def test_other_machines_arenas_are_imported_in_the_background_and_not_yet_is_never_absent():
    m1, m2 = (
        owner_arena("m1", FakeCuMemDriver()),
        ka.AnonArena.create("m2", {0: SEG}, segment_bytes=SEG, lock=False),
    )
    drv = FakeCuMemDriver()
    remote = kr.RemoteArenas(
        "m0",
        device=3,
        importer=lambda e: ka.import_export(e, handle="fabric", device=3, driver=drv),
        start=False,
    )
    try:
        g = Grains("m1", 0, 1, 2, 2)
        with pytest.raises(kr.NotReady):
            remote.address(g)  # not offered yet
        assert remote.offer({"m0": {"kind": "cumem"}, "m1": m1.export(), "m2": m2.export()}) == 1
        with pytest.raises(kr.NotReady):
            remote.address(g)  # offered, not imported yet
        with pytest.raises(ka.ArenaError, match="network path") as refused:
            remote.address(Grains("m2", 0, 0, 0, 1))
        assert not isinstance(
            refused.value, kr.NotReady
        )  # a private arena of another machine: a real "no"
        assert remote.import_pending() == 1 and remote.wait(["m1"], timeout=0)
        m1.view(g)[:4] = b"m1m1"
        assert (
            ctypes.string_at(remote.address(g), 4) == b"m1m1"
        )  # this GPU's mapping of m1's host memory
        assert remote.spans([g]) == [(remote.address(g), 2 * GRAIN_BYTES)]
        assert remote.source(g) == ("m1", 1) and remote.source(Grains("m1", 1, 0, 0, 1)) == (
            "m1",
            2,
        )
        assert remote.offer({"m1": m1.export()}) == 0  # the same export again: nothing to do
        remote.offer({"m1": dict(m1.export(), pid=12345)})
        assert "restarted" in remote.failed["m1"]
        assert not remote.wait(["m1", "m9"], timeout=0)
    finally:
        remote.close()
        m1.close()
        m2.close()
    assert drv.live()["maps"] == 0 and drv.live()["vas"] == 0


def test_the_background_thread_imports_and_retries():
    m1 = owner_arena("m1", FakeCuMemDriver())
    drv, attempts = FakeCuMemDriver(), []

    def flaky(export):
        attempts.append(1)
        if len(attempts) == 1:
            raise ka.ArenaError(
                "cuMemImportFromShareableHandle(FABRIC) failed: CUDA_ERROR_NOT_READY"
            )
        return ka.import_export(export, handle="fabric", device=0, driver=drv)

    remote = kr.RemoteArenas("m0", device=0, importer=flaky, backoff_s=0.001)
    try:
        remote.offer({"m1": m1.export()})
        assert remote.wait(["m1"], timeout=10)
        assert len(attempts) == 2 and "m1" in remote.import_s and "m1" not in remote.failed
        local = ka.AnonArena.create("m0", {0: SEG}, segment_bytes=SEG, lock=False)
        remote.set_local(local)
        assert remote.source(Grains("m0", 0, 0, 0, 1)) is None
        assert remote.address(Grains("m0", 0, 0, 3, 1)) == local.address(Grains("m0", 0, 0, 3, 1))
    finally:
        remote.close()
        local.close()
        m1.close()


def importing(drv: FakeCuMemDriver, device: int = 0):
    return kr.RemoteArenas(
        "m0",
        device=device,
        start=False,
        importer=lambda e: ka.import_export(e, handle="fabric", device=device, driver=drv),
    )


def test_import_at_start_maps_every_expected_arena_on_the_calling_thread_and_never_after():
    """TRTLLM_KV_POOL_IMPORT_AT_START: the engine waits for the machines' exports (one comes while it waits), checks
    the machine's mappings, maps them all on its own thread -- counted and timed per phase --, then seals: an export
    offered later is never mapped, and nothing more is counted."""
    import threading

    m1, m2, m3 = (owner_arena(m, FakeCuMemDriver()) for m in ("m1", "m2", "m3"))
    drv = FakeCuMemDriver()
    remote = importing(drv)
    local = ka.AnonArena.create("m0", {0: SEG}, segment_bytes=SEG, lock=False)
    try:
        remote.set_local(local)
        assert remote.offer({"m0": {"kind": "cumem"}, "m1": m1.export()}) == 1
        late = threading.Timer(0.05, lambda: remote.offer({"m2": m2.export()}))
        late.start()
        before = ka.cumem_calls()
        summary = remote.import_at_start(3, timeout_s=10, slots=4, local_segments=2)
        late.join()
        after = ka.cumem_calls()
        assert {
            k: after[k] - before[k] for k in ("import_handle", "map", "set_access", "reserve")
        } == {
            "import_handle": 6,
            "map": 6,
            "set_access": 4,
            "reserve": 4,
        }  # 3 segments, 2 nodes per arena
        assert (
            summary["arenas"] == 2
            and summary["segments"] == 6
            and summary["gib"] == round(6 * SEG / 2**30, 1)
        )
        assert (summary["mappings"], summary["machine_mappings"], summary["limit"]) == (
            8,
            32,
            1 << 18,
        )
        assert set(summary["per_arena"]) == {"m1", "m2"} and remote.sealed
        for cost in summary["per_arena"].values():
            assert (cost["segments"], cost["nodes"], cost["bytes"]) == (3, 2, 3 * SEG)
            assert all(
                cost[k] >= 0 for k in ("import_s", "map_s", "access_s", "reserve_s", "wall_s")
            )
        assert summary["map_ms_per_segment"] >= 0 and summary["import_ms_per_segment"] >= 0
        g = Grains("m2", 1, 0, 1, 1)
        m2.view(g)[:2] = b"ok"
        assert ctypes.string_at(remote.address(g), 2) == b"ok"
        assert (
            remote.offer({"m3": m3.export()}) == 0
        )  # sealed: offered after the start, never imported
        assert "m3" in remote.late and "never mapped" in remote.failed["m3"]
        assert remote.import_pending() == 0 and ka.cumem_calls() == after  # serving maps nothing
        with pytest.raises(ka.ArenaError, match="never mapped"):
            remote.address(Grains("m3", 0, 0, 0, 1))
        assert remote.describe()["sealed"] and remote.describe()["late"] == ["m3"]
    finally:
        remote.close()
        local.close()
        for a in (m1, m2, m3):
            a.close()
    assert drv.live()["maps"] == 0


def test_import_at_start_says_its_wait_and_what_the_imports_cost_the_host(capsys):
    """The engines wait for the movers' arenas at the pool's start -- bounded, said every `say_s`, never
    once serving -- and the summary carries the wait and this machine's / this process's memory before and after the
    imports (every NUMA node's MemFree, VmRSS, VmPTE): a sample of what IMPORT_AT_START costs."""
    import threading

    m1, m2 = owner_arena("m1", FakeCuMemDriver()), owner_arena("m2", FakeCuMemDriver())
    drv = FakeCuMemDriver()
    remote = importing(drv)
    readings = iter(
        [
            {
                "MemFree": 100 << 30,
                "MemAvailable": 120 << 30,
                "numa_free": {0: 60 << 30, 1: 40 << 30},
                "VmRSS": 2 << 30,
                "VmPTE": 1 << 20,
            },
            {
                "MemFree": 99 << 30,
                "MemAvailable": 119 << 30,
                "numa_free": {0: 59 << 30, 1: 40 << 30},
                "VmRSS": 3 << 30,
                "VmPTE": 3 << 20,
            },
        ]
    )
    try:
        remote.offer({"m1": m1.export()})
        late = threading.Timer(0.3, lambda: remote.offer({"m2": m2.export()}))
        late.start()
        summary = remote.import_at_start(2, timeout_s=10, say_s=0.1, memory=lambda: next(readings))
        late.join()
        err = capsys.readouterr().err
        assert (
            "waiting for the host arenas at the start (TRTLLM_KV_POOL_IMPORT_AT_START): 1 of 2 offered"
            in err
        )
        assert summary["wait_s"] >= 0.25 and summary["arenas"] == 2
        host = summary["host"]
        assert host["before"]["numa0_free"] == 60.0 and host["after"]["numa0_free"] == 59.0
        assert host["change"] == {
            "MemFree": -1.0,
            "MemAvailable": -1.0,
            "VmRSS": 1.0,
            "VmPTE": 0.002,
            "VmPin": None,
            "numa0_free": -1.0,
            "numa1_free": 0.0,
        }
    finally:
        remote.close()
        m1.close()
        m2.close()


def test_host_memory_now_reads_this_machine_and_this_process():
    now = kr.host_memory_now()
    assert now["MemFree"] > 0 and now["MemAvailable"] > 0 and now["VmRSS"] > 0
    assert now["numa_free"] and all(v > 0 for v in now["numa_free"].values())


@pytest.mark.parametrize("why", ["machine_mappings", "timeout", "import_failed"])
def test_import_at_start_refuses_to_start_and_never_half_maps(why):
    """Over the pool's share of the machine's GPU mappings it maps nothing; a machine whose export never comes, or
    an import that fails, and the pool does not start -- never a pool that maps once it serves."""
    m1, m2 = owner_arena("m1", FakeCuMemDriver()), owner_arena("m2", FakeCuMemDriver())
    drv = FakeCuMemDriver()
    remote = importing(drv)
    if why == "import_failed":

        def failing(export):
            if export["machine"] == "m2":
                raise ka.ArenaError(
                    "cuMemImportFromShareableHandle(FABRIC) failed: CUDA_ERROR_INVALID_VALUE"
                )
            return ka.import_export(export, handle="fabric", device=0, driver=drv)

        remote = kr.RemoteArenas("m0", device=0, start=False, importer=failing, retries=1)
    try:
        remote.offer({"m1": m1.export(), **({} if why == "timeout" else {"m2": m2.export()})})
        before = ka.cumem_calls()
        expect, kw = 2, {}
        if (
            why == "machine_mappings"
        ):  # 6 segments here and 2 of the own machine's, 4 engines: 32 > 31
            kw = dict(slots=4, local_segments=2, limit=31)
        elif why == "timeout":
            expect, kw = 3, dict(timeout_s=0.05)
        match = {
            "machine_mappings": "over the pool's 31",
            "timeout": "1 of the 3 host arenas",
            "import_failed": "imports at the pool's start failed",
        }[why]
        with pytest.raises(ka.ArenaError, match=match):
            remote.import_at_start(expect, **kw)
        if why == "machine_mappings":
            assert ka.cumem_calls() == before and drv.live()["maps"] == 0  # nothing mapped
        if why == "timeout":
            assert not remote.sealed and ka.cumem_calls() == before
    finally:
        remote.close()
        m1.close()
        m2.close()


def test_an_import_reserves_its_addresses_aligned_for_large_gpu_pages():
    """import_export reserves each node's addresses aligned to the segment size up to 1 GiB, whatever the exporter's
    allocation granularity: room for the driver's largest page sizes over the mapping."""

    class Recording(FakeCuMemDriver):
        def reserve(self, size, align):
            self.aligns = getattr(self, "aligns", []) + [align]
            return super().reserve(size, align)

    m1 = owner_arena("m1", FakeCuMemDriver())
    drv = Recording()
    try:
        arena = ka.import_export(m1.export(), handle="fabric", device=0, driver=drv)
        assert drv.aligns == [SEG, SEG] and arena.import_cost["nodes"] == 2
        arena.close()
    finally:
        m1.close()


def test_a_window_page_whose_regions_straddle_two_grain_runs_takes_one_copy_per_piece():
    e4m3, bf16 = (
        3014656,
        655360,
    )  # the Muse Spark window page: 2.875 MiB e4m3 + 0.625 MiB BF16 = 7 grains
    regions = [(0x10000000, e4m3), (0x20000000, bf16)]
    runs = [
        (0x90000000, 6 * GRAIN_BYTES),
        (0xA0000000, GRAIN_BYTES),
    ]  # the free list had no 7 in a row
    tail = 6 * GRAIN_BYTES - e4m3
    load = list(zip(*kr.page_copies(regions, runs, to_host=False)))
    assert load == [
        (0x10000000, 0x90000000, e4m3),
        (0x20000000, 0x90000000 + e4m3, tail),
        (0x20000000 + tail, 0xA0000000, bf16 - tail),
    ]
    save = list(zip(*kr.page_copies(regions, runs, to_host=True)))
    assert save == [(s, d, n) for d, s, n in load]
    d, s, z, ends = kr.plan_copies(
        [(regions, runs), (regions, [(0xB0000000, 7 * GRAIN_BYTES)])], to_host=False
    )
    assert ends == [3, 5] and sum(z) == 2 * (e4m3 + bf16)
    with pytest.raises(ka.ArenaError):
        kr.page_copies(
            regions, [(0x90000000, 6 * GRAIN_BYTES)], to_host=False
        )  # 6 grains cannot hold the page


def test_a_machines_host_and_device_arenas_resolve_by_location_and_local_hbm_reads_are_paced():
    """Machine m1 exports its host arena (the mover's) and a device arena (a rank's HBM on GPU 2); on this machine
    m0 one rank owns GPU 0's device arena and another rank's GPU 1 arena is offered like any other."""
    m1_host = owner_arena("m1", FakeCuMemDriver())
    m1_dev = ka.CuMemDeviceArena.create("m1", 2, 8 << 20, driver=FakeCuMemDriver())
    m0_dev1 = ka.CuMemDeviceArena.create("m0", 1, 8 << 20, driver=FakeCuMemDriver())
    owned = ka.CuMemDeviceArena.create("m0", 0, 8 << 20, driver=FakeCuMemDriver())
    local = ka.AnonArena.create("m0", {0: SEG}, segment_bytes=SEG, lock=False)
    drv = FakeCuMemDriver()
    remote = kr.RemoteArenas(
        "m0",
        device=0,
        start=False,
        importer=lambda e: ka.import_export(e, handle="fabric", device=0, driver=drv),
    )
    try:
        remote.set_local(local)
        remote.add_owned(owned)
        exports = {
            "m1": m1_host.export(),
            "m1/gpu2": m1_dev.export(),
            "whatever": m0_dev1.export(),
            "m0/gpu0": owned.export(),
        }
        assert kr.arena_id(m1_dev.export()) == "m1/gpu2" and kr.arena_id(m1_host.export()) == "m1"
        assert remote.offer(exports) == 3  # this process's own device arena is not imported again
        g1 = Grains("m1", ka.device_location(2), 0, 3, 2)
        with pytest.raises(kr.NotReady):
            remote.address(g1)
        assert not remote.wait(["m1"], timeout=0)
        assert remote.import_pending() == 3 and remote.wait(["m1", "m0"], timeout=0)
        ctypes.memmove(m1_dev.address(g1), b"m1-hbm", 6)
        assert ctypes.string_at(remote.address(g1), 6) == b"m1-hbm"
        g0 = Grains("m0", ka.device_location(1), 0, 0, 1)
        ctypes.memmove(m0_dev1.address(g0), b"gpu1", 4)
        assert ctypes.string_at(remote.address(g0), 4) == b"gpu1"
        own = Grains("m0", ka.device_location(0), 0, 1, 1)
        assert remote.address(own) == owned.address(own)  # resolved in place, no import
        host1, host0 = Grains("m1", 1, 0, 2, 2), Grains("m0", 0, 0, 1, 1)
        assert remote.address(host0) == local.address(host0)
        assert remote.source(host1) == ("m1", 2) and remote.source(host0) is None
        assert remote.source(g1) == ("m1", 2, "hbm") and remote.source(g0) == ("m0", 1, "hbm")
        assert remote.source(own) == ("m0", 0, "hbm")
        clock = FakeClock()
        lim = kr.SourceLimits("m0", card_bps=1e9, machine_bps=1e10, burst_s=0.0, clock=clock)
        assert (
            lim.reserve(remote.source(host0), 10**9) == 0
            and lim.reserve(remote.source(host0), 10**9) == 0
        )
        assert lim.reserve(remote.source(g0), 10**8) == 0 and lim.reserve(
            remote.source(g0), 10**8
        ) == pytest.approx(0.1)  # GPU 1's NVLink on this machine: paced by its card
    finally:
        remote.close()
        assert (
            drv.live()["maps"] == 0
        )  # the three imports went; the owned and the local arenas are their owners'
        assert owned.address(Grains("m0", ka.device_location(0), 0, 0, 1)) and local.address(
            Grains("m0", 0, 0, 0, 1)
        )
        for a in (m1_host, m1_dev, m0_dev1, owned, local):
            a.close()


def test_a_device_arena_that_cannot_be_imported_is_a_refusal_and_a_restarted_owner_is_caught():
    dev = ka.CuMemDeviceArena.create("m1", 3, 8 << 20, driver=FakeCuMemDriver())

    def refuse(export):
        raise ka.ArenaError(
            "cuMemImportFromShareableHandle(FABRIC) failed: CUDA_ERROR_NOT_PERMITTED"
        )

    remote = kr.RemoteArenas("m0", device=0, start=False, importer=refuse, backoff_s=0)
    try:
        assert remote.offer({"m1/gpu3": dev.export()}) == 1 and remote.import_pending() == 1
        g = Grains("m1", ka.device_location(3), 0, 0, 1)
        with pytest.raises(ka.ArenaError, match="NOT_PERMITTED") as refused:
            remote.address(g)
        assert not isinstance(refused.value, kr.NotReady) and not remote.wait(["m1"], timeout=0)
        remote.offer({"m1/gpu3": dict(dev.export(), pid=4321)})
        assert "rank restarted" in remote.failed["m1/gpu3"]
    finally:
        remote.close()
        dev.close()


# ---------------------------------------------------------------------------------------------------------------
# check_slot: a rank's GPU checked against its machine's arena export before its pool starts


def tray_export(devices_by_numa=None, rank_areas=0, forward=True):
    """A real cuMem arena's export (arena.CuMemArena over the fake driver): two NUMA nodes of two segments each,
    a node's segments forwarded by its GPUs in turn (0, 1 and 2, 3 by default, as on a GB300 tray); with
    `rank_areas`, a context machine's carve-out of that many slots (ctx_side.carve_rank_areas); without `forward`,
    rows that name no forwarding GPU."""
    from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side as kc

    a = ka.CuMemArena.create(
        "m0",
        {0: 2 * SEG, 1: 2 * SEG},
        devices_by_numa=devices_by_numa or {0: [0, 1], 1: [2, 3]},
        segment_bytes=SEG,
        driver=FakeCuMemDriver(),
    )
    try:
        export = a.export()
    finally:
        a.close()
    if not forward:
        export["numa"] = {
            n: [{k: v for k, v in row.items() if k != "forward"} for row in rows]
            for n, rows in export["numa"].items()
        }
    if rank_areas:
        export.update(kc.carve_rank_areas(export, slots=rank_areas, ring_grains=4, check_grains=4))
    return export


def test_check_slot_passes_a_gpu_its_export_places_on_its_driver_s_node(monkeypatch):
    """Every GPU of a GB300 tray (the fake driver: GPU d on node d // 2) on the node its export names -- the segments
    it forwards on a generation machine, its rank areas on a context machine; the mover's mapping, not the order of
    the GPUs; a driver without NUMA (-1) with a one-node export; the real driver unless one is given."""
    drv = FakeCuMemDriver()
    assert [kr.check_slot(tray_export(), d, 4, driver=drv) for d in range(4)] == [0, 0, 1, 1]
    assert [kr.check_slot(tray_export(rank_areas=4), d, 4, driver=drv) for d in range(4)] == [
        0,
        0,
        1,
        1,
    ]
    assert [
        kr.check_slot(tray_export(rank_areas=4, forward=False), d, 4, driver=drv) for d in range(4)
    ] == [0, 0, 1, 1]
    interleaved = FakeCuMemDriver(numa_of={0: 0, 1: 1, 2: 0, 3: 1})
    assert [
        kr.check_slot(tray_export({0: [0, 2], 1: [1, 3]}), d, 4, driver=interleaved)
        for d in range(4)
    ] == [0, 1, 0, 1]
    one = ka.CuMemArena.create(
        "m0",
        {0: 4 * SEG},
        devices_by_numa={0: [0, 1, 2, 3]},
        segment_bytes=SEG,
        driver=FakeCuMemDriver(),
    )
    try:
        no_numa = FakeCuMemDriver(numa_of={d: -1 for d in range(4)})
        assert [kr.check_slot(one.export(), d, 4, driver=no_numa) for d in range(4)] == [0, 0, 0, 0]
    finally:
        one.close()
    made = []
    monkeypatch.setattr(kr, "CuMemDriver", lambda: made.append(1) or FakeCuMemDriver())
    assert kr.check_slot(tray_export(), 3, 4) == 1 and made == [1]


def test_check_slot_refuses_a_gpu_whose_driver_names_another_node_than_its_export():
    """The export's node against the driver's (CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID): another node -- the engine's CUDA
    device index is not the GPU its export numbers it as -- refuses, naming the GPU, both nodes and the likely cause;
    so does a driver without NUMA under a two-node export, and a driver that cannot say."""
    swapped = FakeCuMemDriver(
        numa_of={0: 1, 1: 1, 2: 0, 3: 0}
    )  # as a reordered CUDA_VISIBLE_DEVICES numbers them
    for export, rule in (
        (tray_export(), "the segments it forwards"),
        (tray_export(rank_areas=4), "ring area"),
    ):
        with pytest.raises(kr.SlotMismatch) as refused:
            kr.check_slot(export, 0, 4, driver=swapped)
        text = str(refused.value)
        for words in (
            "GPU 0 of the 4",
            "on m0",
            "NUMA node 0",
            rule,
            "node 1 (CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID)",
            "CUDA_VISIBLE_DEVICES",
            "the pool does not start",
        ):
            assert words in text, (words, text)
    with pytest.raises(kr.SlotMismatch, match="NUMA node 1 .* node -1"):
        kr.check_slot(tray_export(), 2, 4, driver=FakeCuMemDriver(numa_of={2: -1}))
    broken = FakeCuMemDriver()

    def cannot_say(device):
        raise ka.ArenaError("cuDeviceGetAttribute(HOST_NUMA_ID) failed")

    broken.host_numa = cannot_say
    with pytest.raises(
        kr.SlotMismatch, match="the driver does not say its host NUMA node .*HOST_NUMA_ID"
    ):
        kr.check_slot(tray_export(), 1, 4, driver=broken)
    assert isinstance(kr.SlotMismatch("x"), ka.ArenaError)


def test_check_slot_refuses_an_engine_that_sees_one_gpu_of_its_machine_s_four():
    """Per-rank GPU binding: every rank sees one GPU (device 0 of 1), which a four-GPU export puts on node 0 for all
    of them -- refused by the export's forwarding GPUs, or a context machine's four rank areas when its rows name
    none; a device index past the GPUs the engine sees too."""
    drv = FakeCuMemDriver()
    with pytest.raises(
        kr.SlotMismatch,
        match=r"GPU 0 of the 1 .* forwarded by 4 GPUs \[0, 1, 2, 3\].*--gpus-per-task",
    ):
        kr.check_slot(tray_export(), 0, 1, driver=drv)
    with pytest.raises(
        kr.SlotMismatch,
        match=r"GPU 0 of the 1 .* carves 4 context rank areas .*CUDA_VISIBLE_DEVICES",
    ):
        kr.check_slot(tray_export(rank_areas=4, forward=False), 0, 1, driver=drv)
    with pytest.raises(kr.SlotMismatch, match="GPU 4 of the 4 .* no such GPU"):
        kr.check_slot(tray_export(), 4, 4, driver=drv)
    assert (
        kr.forwarding_cards(tray_export()) == [0, 1, 2, 3]
        and kr.forwarding_cards(tray_export(forward=False)) == []
    )


class FakeNvml:
    """pynvml's calls fabric_of makes: a GPU in a completed NVLink fabric registration, unless told otherwise."""

    NVML_GPU_FABRIC_STATE_COMPLETED = 3

    def __init__(self, state=3, status=0, cluster=bytes(range(1, 17)), clique=42, fail=False):
        self.state, self.status, self.cluster, self.clique, self.fail = (
            state,
            status,
            cluster,
            clique,
            fail,
        )
        self.uuids = []

    def nvmlInit(self):
        if self.fail:
            raise RuntimeError("NVML Shared Library Not Found")

    def nvmlDeviceGetHandleByUUID(self, uuid):
        self.uuids.append(uuid)
        return uuid

    def nvmlDeviceGetGpuFabricInfo(self, handle):
        from types import SimpleNamespace

        return SimpleNamespace(
            clusterUuid=self.cluster, status=self.status, cliqueId=self.clique, state=self.state
        )


def test_fabric_of_names_the_nvlink_domain_or_nothing():
    """The GPU's clusterUuid (hex) and cliqueId once the fabric manager completed its registration; else -- no NVML,
    not completed, an error status, an all-zero cluster -- None: unknown, never guessed."""
    nvml = FakeNvml()
    assert kr.fabric_of("GPU-1234", nvml=nvml) == {
        "cluster": bytes(range(1, 17)).hex(),
        "clique": 42,
    }
    assert nvml.uuids == ["GPU-1234"]
    for bad in (
        FakeNvml(state=1),
        FakeNvml(status=3),
        FakeNvml(cluster=bytes(16)),
        FakeNvml(fail=True),
    ):
        assert kr.fabric_of("GPU-1234", nvml=bad) is None


# ---------------------------------------------------------------------------------------------------------------
# CUDA events: recycled, polled (a destroy per batch cost seconds in the kernel driver)


def check_event_reuse(events: kr.CudaEvents, rt: FakeCudart, records: int, in_flight: int) -> None:
    """At most `in_flight` events ever created for `records` records, none destroyed while serving, every one of the
    instance's flag set."""
    stats = events.stats()
    assert rt.calls.get("create", 0) <= in_flight, (
        f"{rt.calls.get('create', 0)} events created for {records} records"
    )
    assert rt.calls.get("destroy", 0) == 0, (
        f"{rt.calls.get('destroy', 0)} events destroyed while serving"
    )
    assert stats["created"] + stats["reused"] == records and stats["destroyed"] == 0
    assert set(rt.created_flags) <= {events._flags}


def cycle(events: kr.CudaEvents, records: int, in_flight: int) -> None:
    """`records` records, at most `in_flight` out at once, each released once it ran (as BatchCopier does)."""
    out = []
    for i in range(records):
        out.append(events.record(7))
        if len(out) == in_flight:
            events.wait(out[0])
            events.release(out.pop(0))
    for event in out:
        events.wait(event)
        events.release(event)


def test_cuda_events_are_recycled_never_one_a_record_and_polled_without_blocking_sync():
    rt, slept = FakeCudart(StreamOrderedCopies(), not_ready=2), []
    events = kr.CudaEvents(runtime=rt, sleep=slept.append)
    cycle(events, 1000, in_flight=4)
    check_event_reuse(events, rt, 1000, in_flight=4)
    assert events.flags == "disable_timing" and set(rt.created_flags) == {rt.cudaEventDisableTiming}
    assert rt.calls.get("synchronize", 0) == 0  # a wait polls: no cudaEventSynchronize spins a core
    assert events.counts["waits"] == 1000 and events.counts["polls"] == 2000 and len(slept) == 2000
    assert max(slept) <= kr.POLL_MAX_S and min(slept) == kr.POLL_FIRST_S
    events.close()  # the free list goes at close
    assert rt.calls["destroy"] == 4 and not rt.live and events.stats()["free"] == 0


def test_a_blocking_sync_pool_sleeps_in_synchronize_and_keeps_its_events_apart():
    rt = FakeCudart(StreamOrderedCopies())
    blocking = kr.CudaEvents(blocking=True, runtime=rt)
    polled = kr.CudaEvents(runtime=rt)
    cycle(blocking, 50, in_flight=2)
    cycle(polled, 50, in_flight=2)
    assert blocking.flags == "disable_timing|blocking_sync" and rt.calls["synchronize"] == 50
    assert rt.created_flags == {
        rt.cudaEventDisableTiming | rt.cudaEventBlockingSync: 2,
        rt.cudaEventDisableTiming: 2,
    }
    assert not set(blocking._free) & set(polled._free)  # never handed across flag sets


def test_past_its_cap_a_released_event_is_destroyed():
    rt = FakeCudart(StreamOrderedCopies())
    events = kr.CudaEvents(runtime=rt, keep=2)
    out = [events.record(7) for _ in range(5)]
    for event in out:
        events.wait(event)
        events.release(event)
    assert (
        rt.calls["destroy"] == 3 and events.counts["destroyed"] == 3 and events.stats()["free"] == 2
    )


def test_a_batch_copier_on_cuda_events_creates_no_event_per_batch_and_destroys_none():
    """BatchCopier's marks through CudaEvents (its default), 200 submits of two batches each: the events of the
    batches in flight are created once, then only reused."""
    st = StreamOrderedCopies()
    rt = FakeCudart(st, not_ready=1)
    events = kr.CudaEvents(runtime=rt, sleep=lambda s: None)
    c = kr.BatchCopier(7, engine=st, events=events, batch_pages=BATCH, max_inflight=4)
    src, dst = Buf(2 * BATCH * PAGE), Buf(2 * BATCH * PAGE)
    for _ in range(200):
        d, s_, z = (
            [dst.page(k) for k in range(2 * BATCH)],
            [src.page(k) for k in range(2 * BATCH)],
            [PAGE] * 2 * BATCH,
        )
        c.wait(c.submit(d, s_, z))
    check_event_reuse(events, rt, 400, in_flight=4)


# ---------------------------------------------------------------------------------------------------------------
# every thread's CUDA calls on the pool's GPU (a copy thread's first event call made a context on GPU 0)


def on_thread(fn, name: str):
    """fn() on a new thread named `name` (the runtime's device 0 until something binds it); its result."""
    out = {}

    def run():
        try:
            out["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - re-raised on the test's thread
            out["error"] = exc

    t = threading.Thread(target=run, name=name)
    t.start()
    t.join(10)
    if "error" in out:
        raise out["error"]
    return out["value"]


def devices_of(rt: FakeCudart, thread: str) -> set:
    """The devices `thread`'s event calls ran on."""
    return {device for _call, name, device in rt.on_device if name == thread}


def device_calls(rt: FakeCudart) -> dict:
    return {k: rt.calls.get(k, 0) for k in ("get_device", "set_device")}


def _check(ok: bool, why: str) -> None:
    assert ok, why


def owner_only(rt: FakeCudart, owner: int) -> None:
    """No GPU but `owner` ever got a primary context made or made current (FakeCudart.contexts)."""
    others = sorted(set(rt.contexts) - {owner})
    assert not others, (
        f"contexts on GPUs {others}: {[c for c in rt.on_device if c[2] != owner][:4]}"
    )


@pytest.fixture(params=[False, True], ids=["guard", "ablated"])
def ablated(request, monkeypatch):
    """The guard as it is, or taken out (DeviceGuard.bind does nothing): what earlier code did."""
    if request.param:
        monkeypatch.setattr(kr.DeviceGuard, "bind", lambda self: None)
    return request.param


def judged(ablated: bool, check) -> None:
    """`check()` passes with the guard; with it ablated the same check must fail."""
    if ablated:
        with pytest.raises(AssertionError):
            check()
    else:
        check()


@pytest.mark.parametrize("first", ["record", "wait", "query", "release"])
def test_a_pool_threads_first_event_call_binds_it_to_the_events_gpu(first, ablated):
    """The engine thread made the events on GPU 2 (its current device); a pool thread starts on device 0. Whatever
    its first call, it is moved to GPU 2 before it (counted, once): no context is ever made or made current on any GPU
    but 2, and its later calls make no device call at all. With the guard ablated the thread's calls go to GPU 0."""
    rt = FakeCudart(StreamOrderedCopies())
    rt.cudaSetDevice(2)  # the engine thread, on the rank's GPU
    events = kr.CudaEvents(runtime=rt)
    made = events.record(7)
    assert (
        events.guard.device == 2 and events.counts["thread_binds"] == 0
    )  # the engine thread: nothing to move

    def pool_thread():
        assert rt.device() == 0  # where its runtime calls would go
        event = events.record(7) if first == "record" else made
        if first != "record":
            getattr(events, first)(made)
        bound, before = rt.device(), device_calls(rt)
        events.wait(event)
        events.query(event)
        return bound, before, device_calls(rt)

    bound, before, after = on_thread(pool_thread, f"kvpool-{first}")
    judged(ablated, lambda: owner_only(rt, 2))
    if ablated:
        return
    assert bound == 2 and before == after  # bound once; nothing more to it
    assert devices_of(rt, f"kvpool-{first}") == {2}  # not one event call of it on GPU 0
    assert events.counts["thread_binds"] == 1 and events.stats()["thread_binds"] == 1
    on_thread(lambda: events.query(made), "kvpool-second")  # every new thread is bound in its turn
    assert events.counts["thread_binds"] == 2 and devices_of(rt, "kvpool-second") == {2}
    owner_only(rt, 2)


def test_an_explicit_device_wins_and_a_thread_on_two_gpus_is_bound_back_for_each():
    """`device` names the GPU whatever the creating thread's; a thread that calls the events of two GPUs is moved
    for each, every call on its own events' GPU."""
    rt = FakeCudart(StreamOrderedCopies())
    events, other = (
        kr.CudaEvents(runtime=rt, device=2),
        kr.CudaEvents(runtime=rt, device=1),
    )  # made on device 0
    assert (events.guard.device, other.guard.device) == (2, 1)
    e = events.record(7)
    f = other.record(7)
    events.wait(e)
    other.wait(f)
    assert [(call, device) for call, _name, device in rt.on_device] == [
        ("create", 2),
        ("record", 2),
        ("create", 1),
        ("record", 1),
        ("query", 2),
        ("query", 1),
    ]
    assert set(rt.contexts) == {1, 2}  # the thread started on GPU 0 and never made a context there
    assert events.counts["thread_binds"] == 2 and other.counts["thread_binds"] == 2
    before = device_calls(rt)
    events.query(e)
    events.query(e)
    assert device_calls(rt) == {
        "get_device": before["get_device"] + 1,
        "set_device": before["set_device"] + 1,
    }


def test_a_runtime_stand_in_without_devices_binds_nothing():
    class NoDevices:  # FakeCudart's event calls only
        def __init__(self):
            self._rt = FakeCudart(StreamOrderedCopies())
            self.cudaEventDisableTiming, self.cudaEventBlockingSync = 0x2, 0x1
            self.cudaError_t = FakeCudart.cudaError_t

        def __getattr__(self, name):
            if name in ("cudaGetDevice", "cudaSetDevice"):
                raise AttributeError(name)
            return getattr(self._rt, name)

    events = kr.CudaEvents(runtime=NoDevices())
    assert events.guard is None
    events.wait(events.record(7))
    assert events.counts["thread_binds"] == 0 and events.counts["created"] == 1


def test_the_import_thread_binds_through_the_drivers_use_before_its_first_import():
    """RemoteArenas' background import thread needs no DeviceGuard: its importer, arena.import_export with the
    engine's device (RemoteArenas._import_fabric), makes that GPU's primary context current on the thread
    (CuMemDriver.use) before the first import or map."""
    m1 = owner_arena("m1", FakeCuMemDriver())
    drv, threads = FakeCuMemDriver(), []

    def importer(export):
        threads.append(threading.current_thread().name)
        return ka.import_export(export, handle="fabric", device=2, driver=drv)

    remote = kr.RemoteArenas("m0", device=2, importer=importer)
    try:
        remote.offer({"m1": m1.export()})
        assert remote.wait(["m1"], timeout=10)
        names = [c[0] for c in drv.calls]
        assert (
            threads == ["kvpool-remote-import"] and drv.calls[0] == ("use", 2) and "import" in names
        )
        assert names.index("import") > names.index("use")
    finally:
        remote.close()
        m1.close()


def test_a_copier_binds_a_submitting_thread_before_its_engine_copies_and_the_stats_lines_count_it(
    ablated,
):
    """A save completer or copy thread submits: the bind comes before the engine's first copy, so its copies go to the
    events' GPU too, and no other GPU gets a context; the binds show on the ctx and gen stats lines' events."""
    st = StreamOrderedCopies()
    rt = FakeCudart(st)
    rt.cudaSetDevice(2)
    events = kr.CudaEvents(runtime=rt)
    copied_on = []

    class Engine:  # its copies run where the calling thread's device is
        def copy(self, dsts, srcs, sizes, stream):
            copied_on.append(rt.device())
            return st.copy(dsts, srcs, sizes, stream)

    copier = kr.BatchCopier(7, engine=Engine(), events=events, batch_pages=BATCH)
    src, dst = Buf(BATCH * PAGE), Buf(BATCH * PAGE)

    def save_completer():
        ticket = copier.submit(
            [dst.page(k) for k in range(BATCH)], [src.page(k) for k in range(BATCH)], [PAGE] * BATCH
        )
        copier.wait(ticket)
        return ticket.done

    assert on_thread(save_completer, "kvpool-ctx-save")
    judged(ablated, lambda: (owner_only(rt, 2), _check(copied_on == [2], f"copies on {copied_on}")))
    if ablated:
        return
    assert devices_of(rt, "kvpool-ctx-save") == {2}
    ctx_line = kc.CtxPool._event_counts(SimpleNamespace(save_copier=copier, load_copiers=[]))
    gen_line = kg.GenPool._event_counts(SimpleNamespace(path=SimpleNamespace(copier=copier)))
    assert ctx_line["disable_timing"]["thread_binds"] == 1 and gen_line["thread_binds"] == 1


@pytest.mark.parametrize("regression", ["create_per_record", "destroy_per_release"])
def test_with_an_event_made_per_record_put_back_the_reuse_check_fails(monkeypatch, regression):
    if (
        regression == "create_per_record"
    ):  # the earlier CudaEvents: every released event destroyed, every record new
        monkeypatch.setattr(
            kr.CudaEvents, "release", lambda self, event: self._rt.cudaEventDestroy(event)
        )
    rt = FakeCudart(StreamOrderedCopies())
    events = kr.CudaEvents(
        runtime=rt, keep=0 if regression == "destroy_per_release" else kr.KEEP_EVENTS
    )
    cycle(events, 1000, in_flight=4)
    with pytest.raises(AssertionError):
        check_event_reuse(events, rt, 1000, in_flight=4)


# ---- ctx_side.LOAD_YIELD_MS_ENV / LOAD_DRIVER_COPY_ENV: the loader thread's hold on the GIL


def test_a_submit_yields_the_gil_between_batches_once_it_held_it_long_enough():
    """yield_after_s: a zero sleep between two batches once the submit has run that long since its start or its last
    yield (the fake clock moves 1 ms a read and the submit reads it once a batch after the first and once after a yield;
    the bound is 2.5 ms: yields before the 4th and the 7th of 8 batches); never before the first batch, never with the
    bound off; the copies are the same either way."""
    clock = FakeClock()
    ticks = iter(range(10**6))

    def now():
        return next(ticks) * 1e-3  # 1 ms a read

    for bound, want in ((0.0, 0), (0.0025, 2)):
        st = StreamOrderedCopies()
        c = kr.BatchCopier(
            7,
            engine=st,
            events=st,
            batch_pages=BATCH,
            max_inflight=100,
            sleep=clock.sleep,
            yield_after_s=bound,
            clock=now,
        )
        src, dst = Buf(8 * BATCH * PAGE), Buf(8 * BATCH * PAGE)
        ctypes.memmove(src.base, bytes(range(256)) * (8 * BATCH * PAGE // 256), 8 * BATCH * PAGE)
        n = 8 * BATCH
        t = c.submit([dst.page(k) for k in range(n)], [src.page(k) for k in range(n)], [PAGE] * n)
        c.wait(t)
        assert dst.read(0, n * PAGE, st) == src.read(0, n * PAGE)
        assert c.stats.get("yields", 0) == len([s for s in clock.slept if s == 0]) == want
        assert t.batches == 8
        clock.slept.clear()


@pytest.mark.parametrize(
    "value,ok", [("", True), ("0", True), ("2.5", True), ("x", False), ("-1", False)]
)
def test_load_yield_env(value, ok):
    env = {kc.LOAD_YIELD_MS_ENV: value}
    if ok:
        assert kc.load_yield_s(env) == (float(value) / 1e3 if value else 0.0)
    else:
        with pytest.raises(ValueError, match=kc.LOAD_YIELD_MS_ENV):
            kc.load_yield_s(env)


def test_load_driver_copy_env_picks_the_engine_and_refuses_a_failed_self_test(monkeypatch):
    """Off (unset / 0): None, BatchCopier's default engine. On: gen_side.DriverBatchCopy (takes numpy arrays, a CDLL
    call) after its host-to-device self-test on the rank's GPU; a failed self-test stops the start."""
    assert (
        kc.load_copy_engine(0, {}) is None
        and kc.load_copy_engine(0, {kc.LOAD_DRIVER_COPY_ENV: "0"}) is None
    )
    with pytest.raises(ValueError, match=kc.LOAD_DRIVER_COPY_ENV):
        kc.load_copy_engine(0, {kc.LOAD_DRIVER_COPY_ENV: "yes"})
    made, tested = [], []

    class Engine:
        takes_arrays = True

        def __init__(self):
            made.append(self)

    monkeypatch.setattr(kg, "DriverBatchCopy", Engine)
    monkeypatch.setattr(kc, "_driver_copy_h2d_self_test", lambda engine, dev: tested.append(dev))
    engine = kc.load_copy_engine(3, {kc.LOAD_DRIVER_COPY_ENV: "1"})
    assert engine is made[0] and engine.takes_arrays and tested == [3]
    monkeypatch.setattr(
        kc, "_driver_copy_h2d_self_test", lambda engine, dev: "bytes differ after the copy"
    )
    with pytest.raises(RuntimeError, match="self-test: bytes differ"):
        kc.load_copy_engine(3, {kc.LOAD_DRIVER_COPY_ENV: "1"})

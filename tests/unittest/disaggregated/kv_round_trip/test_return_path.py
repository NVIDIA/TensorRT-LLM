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
"""CPU tests of the KV round trip return path.

The info exchange and the native protocol (READY / GRANT / CREDIT / CHUNK_DONE / ACK / CANCEL / ABORT) of
the direct form with the host build of the engines over real ZeroMQ sockets on 127.0.0.1. Needs a host C++
compiler and libzmq (pyzmq's copy is enough).
"""

import time
from types import SimpleNamespace

import numpy as np
import pytest
from return_path_fakes import (  # noqa: F401  (host_engine: fixture)
    FakeCtxCore,
    FakeGenCore,
    cfg,
    host_engine,
    make_request,
    needs_engine,
    pp4_tep4_layout,
    records,
    return_path_native,
    transport_return_path,
    wait_poll,
)

pytestmark = pytest.mark.cpu_only


def test_info_roundtrip():
    b = transport_return_path.pack_info(7, 3, "tcp://1.2.3.4:5", 0x1000, 0x2000, 1, b"\x01" * 64)
    d = transport_return_path.unpack_info(b)
    assert d["epoch"] == 7 and d["ctx_rank"] == 3 and d["endpoint"] == "tcp://1.2.3.4:5"
    assert (
        d["region_base"] == 0x1000 and d["region_size"] == 0x2000 and d["handles"] == b"\x01" * 64
    )


def test_config_defaults_are_the_tuned_values():
    c = transport_return_path.ReturnPathConfig()
    assert c.ce_batch == 256 and c.stream_priority == 1 and c.reuse_after_s == 120.0
    assert (
        c.write_window_s == 4.0
        and c.copy_bound_s == 30.0
        and c.poll_us == 100
        and c.stats_s == 30.0
        and c.bind_host == ""
    )
    assert c.info_attempt_s == 5.0 and c.info_deadline_s == 300.0


@needs_engine
@pytest.mark.parametrize("late", [False, True])
def test_info_fetch_retries_a_busy_context_listener(late):
    """A busy context listener answers late or only a later request; the fetch still connects.

    ``late`` False: only the third request is answered. ``late`` True: every request is answered late, the
    first answer after the second request went out; one socket stays open over the attempts.
    """
    import threading

    import zmq

    router = zmq.Context.instance().socket(zmq.ROUTER)
    router.setsockopt(zmq.LINGER, 0)
    port = router.bind_to_random_port("tcp://127.0.0.1")
    stop = threading.Event()
    seen = []

    def serve():
        while not stop.is_set():
            if not router.poll(20):
                continue
            ident, kind, _ = router.recv_multipart()
            seen.append(kind)
            if late and len(seen) == 1:
                time.sleep(
                    0.5
                )  # past the first attempt: the answer to request 1 comes after request 2
            if late or len(seen) == 3:
                router.send_multipart([ident, transport_return_path.MSG_INFO, b"info"])

    th = threading.Thread(target=serve, daemon=True)
    th.start()
    src = np.zeros(1 << 16, np.uint8)
    gen = transport_return_path.ReturnPathTransport(
        "gen",
        instance_name="gen",
        instance_rank=0,
        device_id=0,
        config=cfg(info_attempt_s=0.3, info_deadline_s=10.0),
        cuda=False,
        source_ranges=[(int(src.ctypes.data), src.size)],
    )
    got = []

    def connect(instance, rank, info):
        got.append((instance, rank, info))
        gen._peers[(instance, rank)] = SimpleNamespace(imported=None)
        return True

    gen.connect_peer = connect
    try:
        peer = transport_return_path.PeerSetup("ctx", 2, f"tcp://127.0.0.1:{port}")
        gen.setup_peer(peer)
        gen.setup_peer(peer)  # a running fetch is not started twice
        deadline = time.monotonic() + 10
        while not gen.has_peer("ctx", 2) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert gen.has_peer("ctx", 2) and got == [("ctx", 2, b"info")]
        want = 2 if late else 3
        while len(seen) < want and time.monotonic() < deadline:
            time.sleep(0.02)
        assert gen.counters["info_retries"] == want - 1 and gen.counters["info_failed"] == 0
        gen.setup_peer(peer)  # connected: no new fetch
        time.sleep(0.4)
        assert seen == [transport_return_path.MSG_INFO_REQUEST] * want
    finally:
        stop.set()
        th.join(2)
        gen.shutdown()
        router.close()


@needs_engine
def test_info_fetch_gives_up_at_the_deadline():
    import zmq

    router = zmq.Context.instance().socket(zmq.ROUTER)
    router.setsockopt(zmq.LINGER, 0)
    port = router.bind_to_random_port("tcp://127.0.0.1")
    src = np.zeros(1 << 16, np.uint8)
    gen = transport_return_path.ReturnPathTransport(
        "gen",
        instance_name="gen",
        instance_rank=0,
        device_id=0,
        config=cfg(info_attempt_s=0.1, info_deadline_s=0.35),
        cuda=False,
        source_ranges=[(int(src.ctypes.data), src.size)],
    )
    try:
        gen.setup_peer(transport_return_path.PeerSetup("ctx", 0, f"tcp://127.0.0.1:{port}"))
        deadline = time.monotonic() + 5
        while gen.counters["info_failed"] == 0 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert gen.counters["info_failed"] == 1 and not gen.has_peer("ctx", 0)
        assert 2 <= gen.counters["info_retries"] <= 4
        assert not gen._fetching  # the next receive naming the rank may fetch again
    finally:
        gen.shutdown()
        router.close()


def test_info_fetch_settings_are_checked():
    c = transport_return_path.ReturnPathConfig(info_attempt_s=2.0, info_deadline_s=60.0)
    assert c.info_attempt_s == 2.0 and c.info_deadline_s == 60.0
    for bad in (
        dict(info_attempt_s=2.0, info_deadline_s=1.0),
        dict(info_attempt_s=0.0),
        dict(ce_batch=0),
    ):
        with pytest.raises(ValueError):
            transport_return_path.ReturnPathConfig(**bad)


# ---------------------------------------------------------------------------------------------------------
# protocol, host engines
# ---------------------------------------------------------------------------------------------------------


class _Rig:
    """One CTX rank (stage 0) and n GEN ranks in one process, host engines, identity address space."""

    def __init__(self, n_gen=4, n_blocks=96, verify_blocks=0, **cfg_kw):
        self.n_gen = n_gen
        self.n_blocks = n_blocks
        self.ctx_core = FakeCtxCore(0)
        _s, _d, _z, _o, gen_slot, ctx_slot = pp4_tep4_layout(1, 0, 0, 0, 0, n_gen=n_gen)
        self.gen_slot, self.ctx_slot = gen_slot, ctx_slot
        rng = np.random.default_rng(3)
        self.gen_mem = [
            rng.integers(0, 256, size=gen_slot * (n_blocks + 8), dtype=np.uint8)
            for _ in range(n_gen)
        ]
        self.ctx_mem = np.zeros(ctx_slot * (n_blocks + 8), np.uint8)
        self.ctx = transport_return_path.ReturnPathTransport(
            "ctx",
            instance_name="ctx",
            instance_rank=0,
            device_id=0,
            config=cfg(**cfg_kw),
            cuda=False,
            pool_ranges=[(int(self.ctx_mem.ctypes.data), self.ctx_mem.size)],
            identity=True,
            verify_blocks=verify_blocks,
        )
        self.ctx.bind(self.ctx_core, None)
        info = self.ctx.local_info()
        self.gen_cores, self.gens = [], []
        for g in range(n_gen):
            core = FakeGenCore(g)
            t = transport_return_path.ReturnPathTransport(
                "gen",
                instance_name="gen",
                instance_rank=g,
                device_id=0,
                config=cfg(**cfg_kw),
                cuda=False,
                source_ranges=[(int(self.gen_mem[g].ctypes.data), self.gen_mem[g].size)],
                verify_blocks=verify_blocks,
            )
            t.bind(None, core)
            assert t.connect_peer("ctx", 0, info)
            self.gen_cores.append(core)
            self.gens.append(t)
        self.rng = np.random.default_rng(4)

    def add(self, rid, ctx_perm=None, gen_perms=None, writers=None):
        writers = self.n_gen if writers is None else writers
        self.ctx_core.add_return(rid, writers, self.n_blocks)
        ref = np.zeros_like(self.ctx_mem)
        cp = (
            self.rng.permutation(self.n_blocks + 8)[: self.n_blocks]
            if ctx_perm is None
            else ctx_perm
        )
        for g in range(writers):
            gp = (
                self.rng.permutation(self.n_blocks + 8)[: self.n_blocks]
                if gen_perms is None
                else gen_perms[g]
            )
            gb = int(self.gen_mem[g].ctypes.data)
            cb = int(self.ctx_mem.ctypes.data)
            src, dst, sizes, _o, _gs, _cs = pp4_tep4_layout(
                self.n_blocks, g, 0, gb, cb, n_gen=self.n_gen, gen_perm=gp, ctx_perm=cp
            )
            self.ctx_core.metas[(rid, g)] = (src, dst, sizes)
            for s, d, z in zip(src - gb, dst - cb, sizes):
                ref[d : d + z] = self.gen_mem[g][s : s + z]
        return ref

    def submit(self, rid, writers=None, deadline_ms=0):
        for g in range(self.n_gen if writers is None else writers):
            ms = deadline_ms + g if deadline_ms else 0
            self.gens[g].gen_submit(make_request(rid, g, self.n_blocks, deadline_ms=ms))

    def close(self):
        for t in self.gens:
            t.shutdown()
        self.ctx.shutdown()


@needs_engine
@pytest.mark.parametrize(
    "kw",
    [
        dict(),  # one credit per flow, copy engine straight into the destination pages
        dict(ce_batch=8),  # the same credit in many batch calls
        dict(n_blocks=1200),  # 2.4 MiB flows
    ],
)
def test_return_lands_bytes(kw):
    kw = dict(kw)
    n_blocks = kw.pop("n_blocks", 96)
    rig = _Rig(n_blocks=n_blocks, **kw)
    try:
        ref = rig.add(11)
        rig.submit(11)
        res = wait_poll(rig.ctx, 1)
        assert [(r[0], r[1]) for r in res] == [(11, records.CtxStatus.DONE)]
        assert np.array_equal(rig.ctx_mem, ref)
        for core in rig.gen_cores:
            assert core.wait(1)
            assert core.answers == [(11, 0, int(records.Answer.DONE))]
        st = rig.ctx.stats()
        assert st["ctx_credits"] == rig.n_gen and st["ctx_plans"] == rig.n_gen
        g = rig.gens[0].stats()
        assert g["gen_copy_failures"] == 0
        assert g["gen_copy_calls"] == -(-g["gen_descriptors"] // kw.get("ce_batch", 256))
        assert not rig.ctx.ctx_inflight(11)
    finally:
        rig.close()


@needs_engine
@pytest.mark.parametrize("corrupt", [False, True])
def test_content_check_over_the_engines(corrupt):
    """VERIFY over the host engines: the GEN hashes ride the READY.

    A byte changed in a landed page after the engines reported the return (and before the CTX checks it)
    fails the return with detail ``verify_content``.
    """
    n_blocks = 24
    rig = _Rig(n_blocks=n_blocks, verify_blocks=-1)  # TRTLLM_KV_ROUND_TRIP_VERIFY=all
    try:
        rng = np.random.default_rng(9)
        gps = [rng.permutation(n_blocks + 8)[:n_blocks] for _ in range(rig.n_gen)]
        cp = rng.permutation(n_blocks + 8)[:n_blocks]
        ref = rig.add(13, ctx_perm=cp, gen_perms=gps)
        frag = 512
        n_entries = rig.gen_slot // frag
        for g, t in enumerate(rig.gens):
            base = int(rig.gen_mem[g].ctypes.data)
            held = [(i * frag, (i + 1) * frag) for i in range(n_entries)]
            t.set_content_layout(
                lambda base=base, held=held: [(base, rig.gen_slot, rig.gen_slot, held)]
            )
        if corrupt:
            # Block 0 of GEN rank 2 lands at CTX page cp[0], head slice 2 of layer 0's K.
            at = int(cp[0]) * rig.ctx_slot + 2 * frag + 5
            orig = rig.ctx.native_ctx.poll

            def poll():
                out = orig()
                if out:
                    rig.ctx_mem[at] ^= 0x10
                return out

            rig.ctx.native_ctx.poll = poll
        for g, t in enumerate(rig.gens):
            req = make_request(13, g, n_blocks)
            req.fa_page_indices = np.asarray(gps[g], np.int64)
            t.gen_submit(req)
        res = wait_poll(rig.ctx, 1)
        st = rig.ctx.stats()
        if corrupt:
            assert [(r[0], r[1], r[3]) for r in res] == [
                (13, records.CtxStatus.FAILED, "verify_content")
            ]
            assert st["verify_content_mismatch"] == 1
        else:
            assert [(r[0], r[1]) for r in res] == [(13, records.CtxStatus.DONE)]
            assert np.array_equal(rig.ctx_mem, ref)
            assert st.get("verify_content_mismatch", 0) == 0
        assert st["verify_content_flows"] == rig.n_gen
        assert all(t.stats()["verify_content_sent"] == 1 for t in rig.gens)
    finally:
        rig.close()


@needs_engine
def test_ready_carries_the_generation_deadline_to_the_context_core():
    rig = _Rig()
    try:
        rig.add(12)
        rig.submit(12, deadline_ms=3500)
        res = wait_poll(rig.ctx, 1)
        assert [(r[0], r[1]) for r in res] == [(12, records.CtxStatus.DONE)]
        with rig.ctx_core.lock:
            seen = sorted(d for d in rig.ctx_core.lookup_deadlines if d[0] == 12)
        assert seen == [(12, g, 3500 + g) for g in range(rig.n_gen)]
    finally:
        rig.close()


@needs_engine
def test_none_answer_copies_nothing():
    rig = _Rig()
    try:
        rig.submit(31)  # no away record
        for core in rig.gen_cores:
            assert core.wait(1)
            assert core.answers == [(31, 0, int(records.Answer.NONE))]
        assert not np.any(rig.ctx_mem)
        assert rig.ctx.ctx_poll() == []
    finally:
        rig.close()


@needs_engine
def test_destination_wait_then_ready():
    rig = _Rig()
    try:
        ref = rig.add(41)
        rig.ctx_core.no_dest.add(41)
        rig.submit(41)
        t0 = time.monotonic()
        while 41 not in rig.ctx_core.dest_requests and time.monotonic() - t0 < 5:
            time.sleep(0.002)
        assert rig.ctx_core.dest_requests == [41]  # asked once for all four writers
        assert rig.ctx.ctx_inflight(41)
        rig.ctx.ctx_destination_ready(41, records_dest(41, rig.n_blocks))
        res = wait_poll(rig.ctx, 1)
        assert [(r[0], r[1]) for r in res] == [(41, records.CtxStatus.DONE)]
        assert np.array_equal(rig.ctx_mem, ref)
    finally:
        rig.close()


def records_dest(rid, n):
    from return_path_fakes import FakeDest

    return FakeDest(rid, range(n))


@needs_engine
def test_reject_while_waiting_answers_dropped():
    rig = _Rig()
    try:
        rig.add(51)
        rig.ctx_core.no_dest.add(51)
        rig.submit(51)
        t0 = time.monotonic()
        while not rig.ctx.ctx_inflight(51) and time.monotonic() - t0 < 5:
            time.sleep(0.002)
        time.sleep(0.05)
        rig.ctx.ctx_reject(51, "no_dest")
        for core in rig.gen_cores:
            assert core.wait(1)
            assert core.answers == [(51, 0, int(records.Answer.DROPPED))]
        assert not rig.ctx.ctx_inflight(51)
    finally:
        rig.close()


@needs_engine
def test_gen_abort_suppresses_answer_and_ctx_fails_quiesced():
    rig = _Rig(n_gen=1)
    try:
        rig.add(61)
        rig.ctx_core.busy.add(61)  # the CTX keeps the READY waiting
        rig.submit(61)
        time.sleep(0.05)
        rig.gens[0].gen_abort(61)
        t0 = time.monotonic()
        while rig.gens[0].gen_inflight(61) and time.monotonic() - t0 < 5:
            time.sleep(0.002)
        assert not rig.gens[0].gen_inflight(61)
        rig.ctx_core.busy.discard(61)  # the CTX now plans a flow the GEN has given up
        res = wait_poll(rig.ctx, 1)
        assert [(r[0], r[1]) for r in res] == [(61, records.CtxStatus.FAILED)]
        time.sleep(0.05)
        assert rig.gen_cores[0].answers == []  # the core resolves an aborted rid through FENCED
        assert not np.any(rig.ctx_mem)
        assert not rig.ctx.ctx_inflight(61)
    finally:
        rig.close()


@needs_engine
def test_ctx_abort_answers_dropped_after_quiesce():
    rig = _Rig(n_gen=2)
    try:
        rig.add(71)
        rig.submit(71)
        rig.ctx.ctx_abort(71)
        res = wait_poll(rig.ctx, 1, timeout=5)
        # aborted before or after landing: either way one terminal status and no flow left in flight
        assert len(res) <= 1
        t0 = time.monotonic()
        while rig.ctx.ctx_inflight(71) and time.monotonic() - t0 < 5:
            time.sleep(0.002)
        assert not rig.ctx.ctx_inflight(71)
        for core in rig.gen_cores:
            assert core.wait(1)
            assert core.answers[0][2] in (int(records.Answer.DONE), int(records.Answer.DROPPED))
    finally:
        rig.close()


@needs_engine
def test_source_outside_pool_is_never_read():
    rig = _Rig(n_gen=1)
    try:
        rig.add(81, writers=1)
        src, dst, sizes = rig.ctx_core.metas[(81, 0)]
        src = src.copy()
        src[0] = 64  # an address outside the GEN pool
        rig.ctx_core.metas[(81, 0)] = (src, dst, sizes)
        rig.submit(81, writers=1)
        res = wait_poll(rig.ctx, 1)
        assert [(r[0], r[1]) for r in res] == [(81, records.CtxStatus.FAILED)]
        assert rig.gen_cores[0].wait(1)
        assert rig.gen_cores[0].answers == [(81, 0, int(records.Answer.DROPPED))]
        assert rig.gens[0].stats()["gen_src_rejects"] == 1
    finally:
        rig.close()


@needs_engine
def test_many_returns_in_flight():
    rig = _Rig(n_blocks=32)
    try:
        refs = {}
        for rid in range(100, 130):
            refs[rid] = rig.add(rid)
        for rid in refs:
            rig.submit(rid)
        res = wait_poll(rig.ctx, len(refs), timeout=20)
        assert sorted(r[0] for r in res) == sorted(refs)
        assert all(r[1] == records.CtxStatus.DONE for r in res)
        for core in rig.gen_cores:
            assert core.wait(len(refs))
        lat = rig.gens[0].native_gen.samples(0)
        assert len(lat) == len(refs)
    finally:
        rig.close()


@needs_engine
def test_native_planner_rejects_overlapping_sources():
    rig = _Rig(n_gen=1)
    try:
        rig.add(91, writers=1)
        src, dst, sizes = rig.ctx_core.metas[(91, 0)]
        src = src.copy()
        src[1] = src[0]  # two fragments read the same GEN bytes
        rig.ctx_core.metas[(91, 0)] = (src, dst, sizes)
        rig.submit(91, writers=1)
        assert rig.gen_cores[0].wait(1)
        assert rig.gen_cores[0].answers == [(91, 0, int(records.Answer.DROPPED))]
        # The destination goes back to the core: reported FAILED (detail "plan"), then no longer in flight.
        res = wait_poll(rig.ctx, 1, timeout=5)
        assert [(r[0], r[1], r[3]) for r in res] == [(91, records.CtxStatus.FAILED, "plan")]
        assert not rig.ctx.ctx_inflight(91)
        assert rig.ctx.stats()["ctx_plan_invalid"] == 1
        assert not np.any(rig.ctx_mem)
    finally:
        rig.close()


@needs_engine
def test_abort_while_copies_pending_answers_once_quiesced():
    """A core abort while the copies run suppresses the answer and fences only once they completed.

    The copy events of the flow are held (host fault hook); once they complete the GEN fences the flow and the
    CTX reports the destination FAILED.
    """
    lib = return_path_native.load(False)
    return_path_native.set_fault(lib, return_path_native.FAULT_RESET)
    rig = _Rig(n_gen=1)
    try:
        rig.add(301, writers=1)
        return_path_native.set_fault(lib, return_path_native.FAULT_HOLD_EVENTS, 1)
        rig.submit(301, writers=1)
        t0 = time.monotonic()
        while rig.gens[0].stats().get("gen_pending_tokens", 0) == 0 and time.monotonic() - t0 < 5:
            time.sleep(0.002)
        rig.gens[0].gen_abort(301)
        time.sleep(0.2)
        # Still copying: in flight on both sides, nothing reported.
        assert rig.gens[0].gen_inflight(301) and rig.ctx.ctx_inflight(301)
        assert rig.ctx.ctx_poll() == []
        return_path_native.set_fault(lib, return_path_native.FAULT_HOLD_EVENTS, 0)
        t0 = time.monotonic()
        while rig.gens[0].gen_inflight(301) and time.monotonic() - t0 < 10:
            time.sleep(0.005)
        assert not rig.gens[0].gen_inflight(301)
        res = wait_poll(rig.ctx, 1, timeout=10)
        assert [(r[0], r[1]) for r in res] == [(301, records.CtxStatus.FAILED)]
        assert rig.gen_cores[0].answers == []
    finally:
        return_path_native.set_fault(lib, return_path_native.FAULT_RESET)
        rig.close()

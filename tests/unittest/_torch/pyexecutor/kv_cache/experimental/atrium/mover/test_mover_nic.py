"""NicAgent over a fake NIXL module: rows split at VRAM registration boundaries, failed transfers (raised or "ERR")
reported as "ERR" with the peer reconnected at its next use."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.nic import NicAgent  # noqa: E402


class FakeAgent:
    def __init__(self, name, cfg):
        self.name, self.calls, self.removed, self.added = name, [], [], 0
        self.fail = None

    def register_memory(self, rows, kind):
        self.calls.append(("reg", kind, rows))

    def get_reg_descs(self, rows, kind):
        return kind, rows

    def deregister_memory(self, desc):
        if self.fail == "deregister":
            raise RuntimeError("deregister failed")
        self.calls.append(("dereg", desc))

    def get_agent_metadata(self):
        return b"meta"

    def add_remote_agent(self, meta):
        self.added += 1
        return f"peer{self.added}"

    def make_connection(self, name):
        pass

    def remove_remote_agent(self, name):
        self.removed.append(name)

    def get_xfer_descs(self, rows, kind):
        return np.asarray(rows)

    def initialize_xfer(self, op, ld, rd, peer):
        return {"op": op, "ld": ld, "rd": rd, "peer": peer}

    def transfer(self, h):
        return "PROC"

    def check_xfer_state(self, h):
        if self.fail == "raise":
            raise RuntimeError("NIXL_ERR_REMOTE_DISCONNECT")
        return self.fail or "DONE"

    def release_xfer_handle(self, h):
        pass


class FakeNixl:
    nixl_agent = FakeAgent

    @staticmethod
    def nixl_agent_config(backends):
        return backends


def test_split_and_failures():
    nic = NicAgent("t", "dev", nixl=FakeNixl)
    nic.register([(1 << 20, 4 << 20)], "VRAM", device=0)  # VRAM [1, 5) MiB
    nic.register([(5 << 20, 4 << 20)], "VRAM", device=0)  # [5, 9) MiB: a row crossing 5 MiB is cut there
    peer = nic.connect("a", b"m")
    h = nic.post("READ", (np.array([4 << 20]), np.array([2 << 20])), "VRAM", 0, np.array([100 << 20]), "DRAM", peer)
    ld = h["ld"]
    assert ld.shape[0] == 2 and list(ld[:, 1]) == [1 << 20, 1 << 20] and list(h["rd"][:, 0]) == [100 << 20, 101 << 20]
    assert nic.state(h) == "DONE" and nic.connect("a", b"m") == peer  # same connection
    for how in ("raise", "ERR"):
        h = nic.post("READ", (np.array([2 << 20]), np.array([1 << 20])), "VRAM", 0, np.array([0]), "DRAM", peer)
        nic.agent.fail = how
        assert nic.state(h) == "ERR"
        nic.agent.fail = None
        new = nic.connect("a", b"m")
        assert new != peer and peer in nic.agent.removed
        peer = new
    assert nic.errors == 2


def test_an_agent_made_by_its_callers_hook_and_a_handle_its_caller_polls():
    """``make``: the caller makes the NIXL agent (its own configuration, the UCX variables it is given, its own
    retries) and the rest is NicAgent's, with the GID index and connect time-out it passes; without them, the same
    agent as ever. ``detach``: a handle the caller polls and releases itself no longer drops its peer's connection
    when it fails here."""
    made = []

    def make(mod, name, env):
        made.append((mod, name, dict(env)))
        return FakeAgent(name, ("cfg",))

    nic = NicAgent("t", "dev", nixl=FakeNixl, tls="rc", make=make, gid_index="5", connect_timeout_s=7.0)
    assert made == [(FakeNixl, "t", {"UCX_TLS": "rc", "UCX_NET_DEVICES": "dev", "UCX_IB_GID_INDEX": "5"})]
    assert nic.connect_timeout_s == 7.0 and nic.registered == [] and nic.errors == 0
    plain = NicAgent("t", "dev", nixl=FakeNixl)
    assert plain.env["UCX_IB_GID_INDEX"] == os.environ.get("TRTLLM_ATRIUM_NIC_GID_INDEX", "3")
    # an explicit empty index is the caller's choice (UCX chooses), not the shared default
    assert NicAgent("t", "dev", nixl=FakeNixl, make=make, gid_index="").env["UCX_IB_GID_INDEX"] == ""
    peer = nic.connect("a", b"m")
    nic.register([(0, 1 << 20)], "VRAM")
    h = nic.post("READ", (np.array([0]), np.array([4096])), "VRAM", 0, np.array([0]), "DRAM", peer)
    nic.detach(h)
    nic.agent.fail = "ERR"
    assert nic.state(h) == "ERR" and nic.connect("a", b"m") == peer  # (its connection stays)


def test_rows_cut_at_remote_vram_pieces():
    nic = NicAgent("t", "dev", nixl=FakeNixl)
    nic.register([(0, 64 << 20)], "DRAM")
    peer = nic.connect("g", b"m")
    # local DRAM rows of 3 MiB; the remote pools' pieces end at 10 MiB: the row at remote [9, 12) MiB is cut
    h = nic.post("READ", (np.array([0, 3 << 20]), np.array([3 << 20, 3 << 20])), "DRAM", 0,
                 np.array([6 << 20, 9 << 20]), "VRAM", peer, remote_device=2, remote_bounds=[0, 10 << 20, 20 << 20])
    rd, ld = h["rd"], h["ld"]
    assert rd.shape[0] == 3 and sorted(rd[:, 1].tolist()) == [1 << 20, 2 << 20, 3 << 20]
    assert set(rd[:, 2].tolist()) == {2} and set(ld[:, 2].tolist()) == {0}
    # local and remote offsets stay paired
    pairs = sorted(zip(ld[:, 0].tolist(), rd[:, 0].tolist()))
    assert all(r - l == 6 << 20 for l, r in pairs)



def test_whole_head_rows_into_a_members_host_arena_are_cut_at_its_registration_pieces():
    """instance_main "ctx": a TEP8 member registers its host arena in pieces of whole head-slice slots (368 KiB window
    slots: 5,698 of them per 2 GiB piece, not a multiple of 8); a whole-head ctx rank carves the same bytes in 8x
    larger slots, so some of its rows span two pieces, and NIXL refuses such a row (NIXL_ERR_NOT_FOUND). The member
    publishes its DRAM pieces; a row is cut at them."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.nic import REG_MAX

    member = NicAgent("m", "dev", nixl=FakeNixl)
    sb, n = 368 << 10, 12000
    base = 1 << 40
    member.register_slots(base, sb, n, "DRAM")
    bounds = member.dram_bounds()
    per = REG_MAX // sb
    assert bounds[:3] == [base, base + per * sb, base + 2 * per * sb] and bounds[-1] == base + n * sb
    assert member.vram_bounds() == []
    ctx = NicAgent("c", "dev", nixl=FakeNixl)
    ctx.register([(0, 1 << 30)], "VRAM", device=0)
    peer = ctx.connect("m", b"m")
    whole = 8 * sb
    k = per // 8  # the whole-head slot that spans the first piece's end
    h = ctx.post("WRITE", (np.array([0, whole]), np.array([whole, whole])), "VRAM", 0,
                 np.array([base + k * whole, base + (k + 1) * whole]), "DRAM", peer, remote_bounds=bounds)
    rd = h["rd"]
    assert rd.shape[0] == 3 and int(rd[:, 1].sum()) == 2 * whole
    b = np.asarray(bounds)
    for r, m in rd[:, :2].tolist():  # every row inside one registration piece
        i = np.searchsorted(b, r, side="right")
        assert b[i - 1] <= r and r + m <= b[i]


def test_stripe_rows_cuts_about_equal_bytes():
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.nic import stripe_rows

    n = np.array([3, 1, 1, 1, 1, 1, 1, 1], np.int64) << 20
    a, b = stripe_rows(n, 2)
    assert a.start == 0 and a.stop == b.start and b.stop == n.size
    assert abs(int(n[a].sum()) - int(n[b].sum())) <= 3 << 20
    assert stripe_rows(n[:1], 2) == [slice(0, 1)]  # one row: one part
    assert [(x.start, x.stop) for x in stripe_rows(np.ones(2, np.int64), 2)] == [(0, 1), (1, 2)]


def test_a_striped_transfer_ends_when_every_part_has():
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.nic import Striped

    one, two = NicAgent("a", "rail0", nixl=FakeNixl), NicAgent("b", "rail1", nixl=FakeNixl)
    p1, p2 = one.connect("g", b"m1"), two.connect("g", b"m2")
    h1 = one.post("READ", (np.array([0]), np.array([1 << 20])), "DRAM", 0, np.array([0]), "VRAM", p1)
    h2 = two.post("READ", (np.array([0]), np.array([1 << 20])), "DRAM", 0, np.array([0]), "VRAM", p2)
    two.agent.fail = "PROC"
    s = Striped([(one, h1), (two, h2)])
    assert s.state() == "PROC" and s.ended == ["DONE", None]  # the first part is released once, not polled again
    two.agent.fail = "ERR"
    assert s.state() == "ERR"  # every part has ended, one in error
    h3 = one.post("READ", (np.array([0]), np.array([1 << 20])), "DRAM", 0, np.array([0]), "VRAM",
                  one.connect("g", b"m1"))
    one.agent.fail = "PROC"
    s = Striped([(one, h3)], failed_to_post=1)  # the second part never started: ERR once the first has ended
    assert s.state() == "PROC"
    one.agent.fail = None
    assert s.state() == "ERR"


def test_large_reads_of_a_peers_gpu_pools_go_over_both_rails():
    """A read of a peer's GPU pools of at least
    nic_stripe_bytes is posted in two parts, one per rail, when both sides have a second agent; smaller reads, reads
    of host arenas and peers without a second agent go over the first rail only."""
    from types import SimpleNamespace as NS

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.backend import KvcmBackend
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.fabric import SlotStore

    one, two = NicAgent("a", "rail0", nixl=FakeNixl), NicAgent("b", "rail1", nixl=FakeNixl)
    for ag in (one, two):
        ag.register([(0, 1 << 30)], "VRAM", device=0)
    me = NS(nic=one, nic2=two, device=0, nic_stripe_bytes=8 << 20, nic_striped=0, nic_stripe_errors=0)
    local = SlotStore("gpu", 0, {1: ((0, 1 << 20),)}, {1: 1024})
    peer = {"owner": "vram:g", "nic": b"m1", "nic2": b"m2",
            "vram": {"device": 2, "groups": {"1": [[1 << 30, 1 << 20]]}, "num_slots": {"1": 1024}, "bounds": []}}
    h = KvcmBackend.nic_transfer(me, "read", local, {1: np.arange(16)}, peer, {1: np.arange(16)})
    assert len(h.parts) == 2 and h.parts[0][0] is one and h.parts[1][0] is two
    assert [int(p[1]["ld"].shape[0]) for p in h.parts] == [8, 8]
    assert KvcmBackend.nic_state(me, h) == "DONE"
    small = KvcmBackend.nic_transfer(me, "read", local, {1: np.arange(4)}, peer, {1: np.arange(4)})
    assert isinstance(small, dict)  # 4 MiB < 8 MiB: one rail
    forced = KvcmBackend.nic_transfer(me, "read", local, {1: np.arange(2)}, peer, {1: np.arange(2)}, stripe=True)
    assert len(forced.parts) == 2
    alone = dict(peer, nic2=None)
    assert isinstance(KvcmBackend.nic_transfer(me, "read", local, {1: np.arange(16)}, alone, {1: np.arange(16)}), dict)


def _fake_nixl(tmp_path, monkeypatch):
    import sys

    pkg = tmp_path / "nixl_cu13"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        "import logging.config\n"
        "logging.config.dictConfig({'version': 1, 'disable_existing_loggers': False,\n"
        "    'handlers': {'h': {'class': 'logging.StreamHandler', 'stream': 'ext://sys.stdout'}},\n"
        "    'loggers': {'atrium-test-nixl': {'handlers': ['h'], 'propagate': False}}})\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "nixl_cu13", raising=False)


class _Closable:
    """A stand-in for TensorRT-LLM's _AsyncStreamHandler: a stream handler with a _closed flag that close() sets."""

    @staticmethod
    def make():
        import io
        import logging

        class AsyncLike(logging.StreamHandler):
            def __init__(self, stream, max_chars=1 << 20, error_wait_s=1.0, flush_timeout_s=5.0):
                super().__init__(stream)
                self.max_chars, self.error_wait_s, self.flush_timeout_s = max_chars, error_wait_s, flush_timeout_s
                self._closed = False

            def close(self):
                self._closed = True
                super().close()

        return AsyncLike(io.StringIO(), max_chars=123)


@pytest.mark.parametrize("knob", ["1", "0", None])
def test_nixl_import_keeps_the_process_logging_handlers(tmp_path, monkeypatch, knob):
    """NIXL's first import runs logging.config.dictConfig, which closes every existing handler (TensorRT-LLM's
    asynchronous stdout handler then writes on the executor thread and blocks it). TRTLLM_ATRIUM_KEEP_LOG_HANDLERS
    unset or 1: nixl_module keeps them open; off: as before."""
    import logging
    import logging.config

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover import nic

    _fake_nixl(tmp_path, monkeypatch)
    if knob is None:
        monkeypatch.delenv(nic.KEEP_LOG_HANDLERS_ENV, raising=False)
    else:
        monkeypatch.setenv(nic.KEEP_LOG_HANDLERS_ENV, knob)
    h = _Closable.make()
    log = logging.getLogger("atrium-test-trtllm")
    log.addHandler(h)
    try:
        assert nic.nixl_module().__name__ == "nixl_cu13"
        assert h._closed is (knob == "0")
        assert logging.getLogger("atrium-test-nixl").handlers  # NIXL's own handler is there either way
        assert logging.config._clearExistingHandlers.__name__ == "_clearExistingHandlers"  # restored
    finally:
        log.removeHandler(h)
        logging.getLogger("atrium-test-nixl").handlers.clear()


def test_a_closed_async_log_handler_is_replaced_by_an_open_one():
    import logging

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover import nic

    log = logging.getLogger("atrium-test-trtllm-2")
    h = _Closable.make()
    fmt = logging.Formatter("X %(message)s")
    h.setFormatter(fmt)
    plain = logging.StreamHandler()  # no _closed flag: left alone
    log.addHandler(h)
    log.addHandler(plain)
    try:
        assert nic.reopen_closed_log_handlers("atrium-test-trtllm-2") == 0
        h.close()
        assert nic.reopen_closed_log_handlers("atrium-test-trtllm-2") == 1
        (new,) = [x for x in log.handlers if x is not plain]
        assert new is not h and type(new) is type(h) and new._closed is False
        assert new.stream is h.stream and new.formatter is fmt and new.max_chars == 123
        assert nic.reopen_closed_log_handlers("atrium-test-trtllm-2") == 0
    finally:
        log.handlers.clear()


def test_log_handlers_state_marks_a_closed_handler():
    import logging

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover import nic

    log = logging.getLogger("atrium-test-trtllm-3")
    h = _Closable.make()
    log.addHandler(h)
    try:
        assert nic.log_handlers_state("atrium-test-trtllm-3") == "AsyncLike"
        h.close()
        assert nic.log_handlers_state("atrium-test-trtllm-3") == "AsyncLike closed"
        assert nic.log_handlers_state("atrium-test-none") == "none"
    finally:
        log.handlers.clear()


@pytest.mark.parametrize("knob", ["1", "0", None])
def test_connector_setup_configures_nixl_logging_and_reports_the_handlers(tmp_path, monkeypatch, knob):
    """At atrium setup (no NIC agent here): with the knob, NIXL's logging is configured without closing anything and
    a TRT-LLM handler closed earlier is replaced; either way the handlers' state is logged."""
    import logging

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import connector
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover import nic

    _fake_nixl(tmp_path, monkeypatch)
    if knob is None:
        monkeypatch.delenv(nic.KEEP_LOG_HANDLERS_ENV, raising=False)
    else:
        monkeypatch.setenv(nic.KEEP_LOG_HANDLERS_ENV, knob)
    said = []

    class Log:
        def info(self, m):
            said.append(("info", m))

        def warning(self, m):
            said.append(("warning", m))

    monkeypatch.setattr(connector, "_log", lambda: Log())
    log = logging.getLogger("TRT-LLM")
    saved = list(log.handlers)
    early = _Closable.make()
    early.close()  # closed before atrium started (another import of NIXL)
    log.handlers = [early]
    try:
        assert connector._keep_log_handlers("gen-x", nic=False) is (knob != "0")
        if knob != "0":
            assert said[0] == ("warning", "[atrium] gen-x: 1 closed TRT-LLM log handler(s) replaced")
            assert said[1] == ("info", "[atrium] gen-x: TRT-LLM log handlers: AsyncLike "
                                       "(TRTLLM_ATRIUM_KEEP_LOG_HANDLERS=1)")
            assert log.handlers[0] is not early and log.handlers[0]._closed is False
        else:
            assert said == [("info", "[atrium] gen-x: TRT-LLM log handlers: AsyncLike closed "
                                     "(TRTLLM_ATRIUM_KEEP_LOG_HANDLERS=0)")]
            assert log.handlers == [early]
    finally:
        log.handlers = saved
        logging.getLogger("atrium-test-nixl").handlers.clear()


def test_every_exported_name_exists():
    """(A change once dropped rail_devices by mistake: the NIC agent then failed to open at setup.)"""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover import nic

    for name in nic.__all__:
        assert hasattr(nic, name), name
    assert nic.rail_devices(6) == "rdma_vf_rail2:1"


def test_the_switch_interval_knob_sets_the_gil_switch_interval(monkeypatch):
    import sys

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import connector

    before = sys.getswitchinterval()
    try:
        monkeypatch.setenv("TRTLLM_ATRIUM_SWITCH_INTERVAL_US", "500")
        assert connector._apply_switch_interval() == "500 us"
        assert abs(sys.getswitchinterval() - 0.0005) < 1e-9
        monkeypatch.setenv("TRTLLM_ATRIUM_SWITCH_INTERVAL_US", "0")
        assert connector._apply_switch_interval().endswith("(CPython default)")
        assert abs(sys.getswitchinterval() - 0.0005) < 1e-9  # 0 leaves it as it is
    finally:
        sys.setswitchinterval(before)


class BlockingAgent(FakeAgent):
    """add_remote_agent of the peer "stuck" does not return until `release` is set (a far side that never answers)."""

    release = None
    threads: list = []

    def add_remote_agent(self, meta):
        import threading

        BlockingAgent.threads.append(threading.get_ident())
        if meta == b"stuck":
            BlockingAgent.release.wait()
        return super().add_remote_agent(meta)


class BlockingNixl(FakeNixl):
    nixl_agent = BlockingAgent


def test_a_connect_that_never_returns_fails_the_caller_after_the_timeout(monkeypatch):
    """Connecting to a peer whose far side does not answer: the caller (a rank's pool thread) gets a TimeoutError
    after the timeout instead of hanging; further connects to that peer fail at once without a new attempt, others
    connect as usual; once the blocked call returns the peer is known."""
    import threading
    import time

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.nic import CONNECT_TIMEOUT_ENV

    monkeypatch.setenv(CONNECT_TIMEOUT_ENV, "0.2")
    BlockingAgent.release, BlockingAgent.threads = threading.Event(), []
    nic = NicAgent("t", "dev", nixl=BlockingNixl)
    ok = nic.connect("good", b"m")
    assert nic.connect("good", b"m") == ok and nic.agent.added == 1
    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        nic.connect("bad", b"stuck")
    assert 0.15 < time.monotonic() - t0 < 5 and nic.connect_timeouts == 1
    n = len(BlockingAgent.threads)
    with pytest.raises(TimeoutError, match="still blocked"):
        nic.connect("bad", b"stuck")
    assert len(BlockingAgent.threads) == n  # (no second attempt while the first is blocked)
    assert nic.connect("other", b"m2") != ok
    BlockingAgent.release.set()
    nic._blocked["bad"].join(5)
    peer = nic.connect("bad", b"stuck")
    assert peer == nic._peers["bad"][1] and nic.connect_timeouts == 1


def test_connect_without_a_limit_runs_on_the_callers_thread(monkeypatch):
    """The default (no limit, opt-in timeout off): the connect is the call it always was, on the caller's thread."""
    import threading

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.nic import CONNECT_TIMEOUT_ENV

    monkeypatch.delenv(CONNECT_TIMEOUT_ENV, raising=False)
    BlockingAgent.release, BlockingAgent.threads = threading.Event(), []
    nic = NicAgent("t", "dev", nixl=BlockingNixl)
    nic.connect("a", b"m")
    assert BlockingAgent.threads == [threading.get_ident()]


def test_a_connect_error_reaches_the_caller():
    class Failing(FakeAgent):
        def add_remote_agent(self, meta):
            raise RuntimeError("NIXL_ERR_BACKEND")

    class FailingNixl(FakeNixl):
        nixl_agent = Failing

    nic = NicAgent("t", "dev", nixl=FailingNixl)
    with pytest.raises(RuntimeError, match="NIXL_ERR_BACKEND"):
        nic.connect("a", b"m")
    assert nic.connect_timeouts == 0 and "a" not in nic._peers


@pytest.mark.parametrize("kind", ["DRAM", "VRAM"])
@pytest.mark.parametrize("failed", [False, True])
def test_deregister_changes_only_successfully_removed_rows(kind, failed):
    nic = NicAgent("t", "dev", nixl=FakeNixl, gid_index="")
    nic.register([(4096, 128), (8192, 256)], "VRAM", device=3)
    nic.register([(4096, 128), (16384, 512)], "DRAM")
    nic.register([(32768, 8)], "DRAM")  # an epoch reader's scratch
    before = list(nic.registered)
    nic.agent.fail = "deregister" if failed else None
    if failed:
        with pytest.raises(RuntimeError, match="deregister failed"):
            nic.deregister([(4096, 128)], kind, device=3)
        assert nic.registered == before
    else:
        nic.deregister([(4096, 128)], kind, device=3)
        assert nic.registered == [r for r in before if r != (4096, 128, kind)]
        assert nic.agent.calls[-1] == (
            "dereg", (kind, [(4096, 128, 3 if kind == "VRAM" else 0, "")]))
    for memory, bounds in (("VRAM", nic.vram_bounds()), ("DRAM", nic.dram_bounds())):
        expected = sorted({x for a, n, k in nic.registered if k == memory
                           for x in (a, a + n)})
        assert bounds == expected

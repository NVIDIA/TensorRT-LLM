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
"""Unit tests for the cross-worker shared L1 (TRTLLM_KV_L1_GLOBAL): hints, the side-channel protocol (grant, decline,
timeout, donor death, lease), the lazy import cache, the target's reservation and loader, and shutdown.

No GPU, no MPI, no torch: two (or more) context workers are in-process objects sharing phase A's simulated device
memory (test_kv_l1_peer.py), so a cross-worker load is checked byte for byte through the real export / lazy import /
copy plan. The node network is an in-process fake with one delivery thread and msgpack on the wire (the real
`ZmqChannel` is covered at the end, also end to end).
"""

import contextlib
import ipaddress
import threading
import time
from collections import deque
from types import SimpleNamespace

import pytest
from test_kv_l1_peer import (
    TPB,
    FakeBus,
    FakeCopier,
    FakeDriver,
    FakeHolders,
    FakeMemory,
    assert_byte_exact,
    cache_sequence,
    fast,
    item,
    make_rank,
    small_chunks,  # noqa: F401 - fixture
    target_pages,
)

from tensorrt_llm._torch.pyexecutor.connectors.l1_peer import global_settings as gs
from tensorrt_llm._torch.pyexecutor.connectors.l1_peer.fabric import PeerFabric
from tensorrt_llm._torch.pyexecutor.connectors.l1_peer.global_protocol import (
    DECLINE,
    EXPORT,
    GONE,
    GRANT,
    PIN,
    READY,
    RELEASE,
    DonorTable,
    GlobalPin,
    GlobalRoute,
    GlobalRoutes,
    GlobalStats,
    decode_tokens,
    encode_tokens,
    hint_of,
    parse_hint,
    parse_reply,
    parse_request,
)
from tensorrt_llm._torch.pyexecutor.connectors.l1_peer.global_service import (
    L1GlobalService,
    StreamCapturing,
)
from tensorrt_llm._torch.pyexecutor.connectors.l1_peer.global_settings import GlobalSettings
from tensorrt_llm._torch.pyexecutor.connectors.l1_peer.protocol import (
    PeerLoad,
    PeerLoadError,
    encode_pages,
)
from tensorrt_llm._torch.pyexecutor.connectors.l1_peer.service import L1PeerService

msgpack = pytest.importorskip("msgpack")

pytestmark = pytest.mark.cpu_only


# ---- the node network ----


class FakeGlobalChannel:
    """`ZmqChannel`'s contract over FakeNet."""

    def __init__(self, net, endpoint, on_request, on_reply, on_send_failure):
        self.net = net
        self.endpoint = endpoint
        self.identity = endpoint.encode()
        self.on_request, self.on_reply, self.on_send_failure = on_request, on_reply, on_send_failure
        self.closed = False
        self.started = False

    def start(self):
        self.started = True

    def send(self, endpoint, message):
        self.net.post(self, True, endpoint, message)

    def reply(self, identity, message):
        self.net.post(self, False, identity, message)

    def drop(self, endpoint):
        self.net.drops.append((self.endpoint, endpoint))

    def close(self, timeout_s=5.0):
        self.net.flush()
        self.closed = True
        return True


class FakeNet:
    """One delivery thread (the I/O threads of every process at once), msgpack on the wire, endpoints that vanish."""

    def __init__(self):
        self.channels = {}
        self.queue = deque()
        self.cond = threading.Condition()
        self.held = set()  # endpoints whose replies are held back
        self.held_items = []
        self.dropped = []
        self.drops = []
        #: Exceptions a delivery raised (a handler bug); every World checks it is empty when it closes.
        self.errors = []
        self.next_port = 41000
        self.stop = False
        self.busy = False
        self.thread = threading.Thread(target=self._main, name="fake-net", daemon=True)
        self.thread.start()

    def factory(self, *, host, port, on_request, on_reply, on_send_failure):
        self.next_port += 1
        channel = FakeGlobalChannel(
            self, f"tcp://{host}:{port or self.next_port}", on_request, on_reply, on_send_failure
        )
        self.channels[channel.endpoint] = channel
        return channel

    def post(self, src, to_donor, dest, message):
        with self.cond:
            if not to_donor and src.endpoint in self.held:
                self.held_items.append((src, to_donor, dest, message))
                return
            self.queue.append((src, to_donor, dest, message))
            self.cond.notify_all()

    def release_held(self):
        with self.cond:
            self.held.clear()
            self.queue.extend(self.held_items)
            self.held_items = []
            self.cond.notify_all()

    def flush(self, timeout=5.0):
        deadline = time.monotonic() + timeout
        with self.cond:
            while (self.queue or self.busy) and time.monotonic() < deadline:
                self.cond.wait(0.01)

    def close(self):
        with self.cond:
            self.stop = True
            self.cond.notify_all()
        self.thread.join(timeout=5)

    def _main(self):
        while True:
            with self.cond:
                while not self.queue and not self.stop:
                    self.cond.wait(0.05)
                if self.stop:
                    return
                src, to_donor, dest, message = self.queue.popleft()
                self.busy = True
            try:
                self._deliver(src, to_donor, dest, message)
            except Exception as exc:  # noqa: BLE001 - recorded, and checked when the world closes
                self.errors.append(repr(exc))
            finally:
                with self.cond:
                    self.busy = False
                    self.cond.notify_all()

    def _deliver(self, src, to_donor, dest, message):
        built = message() if callable(message) else message
        wire = msgpack.unpackb(msgpack.packb(built, use_bin_type=True), raw=False)
        if to_donor:
            channel = self.channels.get(dest)
            if channel is None or channel.closed:
                self.dropped.append((dest, built[0]))
                return
            parsed = parse_request(wire)
            assert parsed is not None, f"malformed request {built!r}"
            channel.on_request(src.identity, parsed)
        else:
            channel = next((c for c in self.channels.values() if c.identity == dest), None)
            if channel is None or channel.closed or src.closed:
                self.dropped.append((dest, built[0]))
                return
            parsed = parse_reply(wire)
            assert parsed is not None, f"malformed reply {built!r}"
            channel.on_reply(src.endpoint, parsed)


# ---- the donor's ready events ----


class EventGate:
    """Ready events of one donor: complete at once, or only when `open()` is called."""

    def __init__(self, done=True):
        self.gate = threading.Event()
        if done:
            self.gate.set()
        self.made = 0

    def open(self):
        self.gate.set()

    def make(self):
        self.made += 1
        gate = self.gate

        class _Event:
            def query(self):
                return gate.is_set()

            def synchronize(self):
                gate.wait(timeout=10)

        return _Event()


# ---- simulated context workers ----


def gfast(**overrides):
    values = dict(
        min_tokens=TPB,
        grant_timeout_s=1.0,
        ready_timeout_s=2.0,
        lease_s=30.0,
        lease_margin_s=5.0,
        offer_wait_s=0.5,
        wait_min_tokens=TPB,
        max_inflight=8,
        import_timeout_s=2.0,
        cooldown_s=60.0,
        failures=2,
        report_s=0.0,
    )
    values.update(overrides)
    return GlobalSettings(**values)


class World:
    """`n` context workers of one rank each, every rank a live L1GlobalService on a shared FakeMemory and FakeNet."""

    def __init__(self, n, gsettings=None, settings=None, start=True):
        self.memory = FakeMemory()
        self.net = FakeNet()
        self.workers = []
        for w in range(n):
            r = make_rank(10 * w, self.memory, num_slots=24 + 8 * w)
            r.rank = 0
            r.worker = w
            r.fabric = PeerFabric(r.driver, 10 * w, r.layout, r.pools)
            r.holders = FakeHolders()
            r.copier = FakeCopier(self.memory)
            r.bus = FakeBus(1)
            r.events = EventGate()
            r.service = L1GlobalService(
                channel=r.bus.endpoint(0),
                fabric=r.fabric,
                holders=r.holders,
                settings=settings or fast(),
                layout=r.layout,
                copier=r.copier,
                stream_factory=lambda: 0x5,
            )
            if start:
                self.start(r, gsettings or gfast())
            self.workers.append(r)

    def start(self, r, gsettings, channel_factory=None, host="10.0.0.1"):
        memory = self.memory
        started = r.service.start_global(
            gsettings,
            channel_factory=channel_factory or self.net.factory,
            remote_fabric_factory=lambda: PeerFabric(
                FakeDriver(10 * r.worker + 5, memory, r.driver.chunks),
                10 * r.worker,
                r.layout,
                r.pools,
            ),
            event_factory=r.events.make,
            host_resolver=lambda _: host,
            thread_init=lambda: None,
        )
        if started:
            r.service.on_routed(
                {}, zero
            )  # the first routing round: warm-up is over, pins are served
        return started

    def endpoint(self, w):
        return self.workers[w].service.endpoints[0]

    def close(self):
        for r in self.workers:
            r.service.shutdown(loaders_stopped=True)
        self.net.close()
        assert not self.net.errors, f"a message handler raised: {self.net.errors}"


@contextlib.contextmanager
def world_of(n, **kwargs):
    """A World shut down inside the test body (the thread-leak check runs before fixture teardown)."""
    world = World(n, **kwargs)
    try:
        yield world
    finally:
        world.close()


def hinted(request_id, tokens, endpoint, hint_tokens=None, **fields):
    it = item(request_id, tokens, **fields)
    it.request.py_scheduling_params = SimpleNamespace(
        kv_l1_hint={
            "ep": endpoint,
            "t": len(tokens) - 1 if hint_tokens is None else hint_tokens,
            "w": "w",
            "r": 0,
        }
    )
    return it


def wait_until(cond, timeout=5.0, step=0.002, poll=()):
    deadline = time.monotonic() + timeout
    while not cond():
        for service in poll:
            service.poll()
        if time.monotonic() > deadline:
            return False
        time.sleep(step)
    return True


def zero(rank, request_id):
    return 0


def mapped(world, target, donor):
    """Route a throwaway hinted request so the target maps the donor (first use), and wait for the mapping."""
    t, d = world.workers[target], world.workers[donor]
    tokens = [9000 + i for i in range(4 * TPB + 1)]
    t.service.on_routed({0: [hinted(1, tokens, world.endpoint(donor))]}, zero)
    assert t.service.gstats.totals.get("skip_importing") == 1
    assert wait_until(lambda: t.service._remote.ready(world.endpoint(donor)))
    t.service.forget(1)
    d.service.poll()


def load(service, request_id, end, pages, ready=None, timeout=5.0):
    """Submit a confirmed load as the connector does and wait for its callback."""
    done = threading.Event()
    result = {}

    def finished(error):
        result["error"] = error
        done.set()

    service.submit(PeerLoad(request_id, -1, 0, end, pages), ready, finished)
    assert done.wait(timeout), "the load never reported back"
    return result["error"]


# ---- settings and protocol ----


def test_settings_defaults_switch_and_validation(monkeypatch):
    for name in (
        gs.GLOBAL_ENV,
        "TRTLLM_KV_L1_PEER",
        gs.LEASE_ENV,
        gs.LEASE_MARGIN_ENV,
        gs.PORT_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    assert not gs.l1_global_enabled()
    monkeypatch.setenv(gs.GLOBAL_ENV, "1")
    assert not gs.l1_global_enabled(), "needs TRTLLM_KV_L1_PEER too"
    monkeypatch.setenv("TRTLLM_KV_L1_PEER", "1")
    assert gs.l1_global_enabled()
    settings = GlobalSettings.from_env()
    assert settings == GlobalSettings()
    assert settings.copy_window_s == 45.0 and "pin cap 4.00 GiB" in settings.describe()
    assert gs.allowed_networks("", "10.1.2.3") == [ipaddress.ip_network("10.1.0.0/16")]
    assert gs.allowed_networks("*", "10.1.2.3") is None
    assert len(gs.allowed_networks("10.0.0.0/8, 192.168.1.0/24", "x")) == 2
    monkeypatch.setenv(gs.ALLOW_ENV, "10.0.0.0/33")
    with pytest.raises(ValueError, match=gs.ALLOW_ENV):
        GlobalSettings.from_env()
    monkeypatch.delenv(gs.ALLOW_ENV)
    monkeypatch.setenv(gs.OFFER_WAIT_ENV, "7")
    assert GlobalSettings.from_env().offer_wait_s == pytest.approx(0.007)
    monkeypatch.setenv(gs.LEASE_ENV, "4")
    with pytest.raises(ValueError, match=gs.LEASE_ENV):
        GlobalSettings.from_env()
    monkeypatch.setenv(gs.LEASE_ENV, "30")
    monkeypatch.setenv(gs.PORT_ENV, "70000")
    with pytest.raises(ValueError, match=gs.PORT_ENV):
        GlobalSettings.from_env()
    monkeypatch.setenv(gs.PORT_ENV, "x")
    with pytest.raises(ValueError, match="not a number"):
        GlobalSettings.from_env()


def test_hint_parsing_rejects_anything_but_a_tcp_endpoint_and_positive_tokens():
    good = parse_hint({"ep": "tcp://10.1.2.3:41234", "t": 100, "w": "ctx0:8000", "r": 2})
    assert good.endpoint == "tcp://10.1.2.3:41234" and good.tokens == 100 and good.rank == 2
    assert parse_hint({"ep": "tcp://node-1.cluster:5", "t": 1}).worker == ""
    assert parse_hint({"ep": "tcp://[fe80::1]:41234", "t": 3}) is not None
    for bad in (
        None,
        "tcp://a:1",
        {"ep": "ipc:///tmp/x", "t": 5},
        {"ep": "tcp://a:0", "t": 5},
        {"ep": "tcp://a:70000", "t": 5},
        {"ep": "tcp://a b:5", "t": 5},
        {"ep": "tcp://a:5", "t": 0},
        {"ep": "tcp://a:5", "t": True},
        {"ep": "tcp://a:5", "t": "5"},
        {"ep": "tcp://a:5"},
    ):
        assert parse_hint(bad) is None, bad
    assert hint_of(item(1, [1, 2])) is None
    it = item(1, [1, 2])
    it.request.py_scheduling_params = SimpleNamespace(kv_l1_hint={"ep": "tcp://h:9", "t": 4})
    assert hint_of(it).tokens == 4


def test_messages_round_trip_and_malformed_ones_are_refused():
    tokens = list(range(1000, 1100))
    assert decode_tokens(encode_tokens(tokens)) == tokens
    pin = [PIN, 7, encode_tokens(tokens), None, "salt", 32]
    wire = msgpack.unpackb(msgpack.packb(pin, use_bin_type=True), raw=False)
    assert parse_request(wire) == pin
    assert parse_request([RELEASE, 7]) == [RELEASE, 7]
    assert parse_request([EXPORT, 1]) == [EXPORT, 1]
    for bad in (
        None,
        [],
        ["?", 1],
        [PIN, 7, b"abc", None, None, 0],  # not whole int32s
        [PIN, 7, b"", None, None, -1],
        [PIN, "7", b"", None, None, 0],
        [PIN, 7, b"", True, None, 0],
        [RELEASE, 1.5],
    ):
        assert parse_request(bad) is None, bad
    grant = [GRANT, 7, 64, list(encode_pages([[1, 2, -1], [4]])), 30.0, 12345]
    parsed = parse_reply(msgpack.unpackb(msgpack.packb(grant, use_bin_type=True), raw=False))
    assert parsed[0] == GRANT and [list(p) for p in parsed[3]] == [[1, 2, -1], [4]]
    assert parsed[5] == 12345
    assert parse_reply([GONE, 12345]) == [GONE, 12345]
    assert parse_reply([DECLINE, 7, "pin_cap"]) == [DECLINE, 7, "pin_cap"]
    assert parse_reply([DECLINE, 7, "x" * 300]) == [DECLINE, 7, "other"], (
        "no peer-chosen stats keys"
    )
    assert parse_reply([READY, 7]) == [READY, 7]
    for bad in (
        [GRANT, 7, 0, [], 1.0, 1],
        [GRANT, 7, 4, [b"abc"], 1.0, 1],
        [GRANT, 7, 4, [], 0, 1],
        [GRANT, 7, 4, [], 1.0],  # no incarnation: an older donor
        [DECLINE, 7, 3],
        [GONE, "x"],
    ):
        assert parse_reply(bad) is None, bad


def test_routes_state_machine_grant_ready_claim_load_release():
    woken = []
    routes = GlobalRoutes(listener=lambda: woken.append(1))
    route = GlobalRoute(5, "tcp://d:1", 64, 8, sent_at=0.0)
    assert routes.expect(route) and not routes.expect(GlobalRoute(5, "tcp://d:1", 64, 8, 0.0))
    assert routes.inflight() == 1 and routes.pending(5) is route and routes.granted_end(5) == 0
    assert not routes.wait_reply(5, 0.01)
    assert routes.on_grant(5, 64, [[1]], 30.0, now=0.1) and not routes.on_grant(
        5, 64, [[1]], 30.0, 0.1
    )
    assert routes.inflight() == 0 and routes.granted_end(5) == 64 and routes.wait_reply(5, 0)
    assert not routes.claim(5), "a route is claimed only after it was offered"
    routes.set_offered(5, True)
    assert routes.claim(5) and routes.claimed(5)
    assert routes.unclaim(5) and not routes.claimed(5)
    routes.set_offered(5, True)
    assert routes.claim(5)
    assert not routes.loadable(5)
    with pytest.raises(PeerLoadError, match="ready_timeout"):
        routes.wait_ready(5, 0.01)
    assert routes.on_ready(5, now=0.2) and routes.loadable(5)
    assert routes.start_load(5) is route and routes.wait_ready(5, 0) is route
    assert not routes.unclaim(5), "a load in progress keeps its claim"
    assert routes.release(5) is None and route.release_requested, (
        "no RELEASE while a copy may be reading"
    )
    assert routes.forget(5) is None and routes.get(5) is route
    assert routes.release(5, loader=True) == "tcp://d:1" and routes.release(5) is None
    routes.expire(1e9, 1.0, 10.0)
    assert len(routes) == 0, "a route forgotten during its load is dropped once released"
    assert woken


def test_routes_decline_timeout_unused_and_shutdown():
    routes = GlobalRoutes()
    routes.expect(GlobalRoute(1, "tcp://d:1", 64, 0, sent_at=0.0))
    routes.expect(GlobalRoute(2, "tcp://d:1", 64, 0, sent_at=0.0))
    routes.expect(GlobalRoute(3, "tcp://d:1", 64, 0, sent_at=0.0))
    routes.on_decline(1, "pin_cap")
    with pytest.raises(PeerLoadError, match="declined"):
        routes.start_load(1)
    assert routes.release(1) is None, "a declined pin needs no release"
    routes.on_grant(3, 64, [[1]], 30.0, now=0.0)
    assert [(r.request_id, why) for r, why in routes.expire(1.0, 1.0, 10.0)] == [(2, "timeout")]
    assert [(r.request_id, why) for r, why in routes.expire(10.0, 1.0, 10.0)] == [
        (2, "timeout"),
        (3, "unused"),
    ]
    routes.release(2)
    routes.release(3)
    routes.expire(20.0, 1.0, 10.0)
    assert len(routes) == 0, "given-up routes are dropped after the TTL"
    routes.expect(GlobalRoute(4, "tcp://d:1", 64, 0, sent_at=0.0))
    routes.on_grant(4, 64, [[1]], 30.0, now=0.0)
    routes.set_offered(4, True)
    routes.claim(4)
    routes.wake_all("shutdown")
    with pytest.raises(PeerLoadError, match="shutdown"):
        routes.wait_ready(4, 1.0)
    assert routes.live_endpoints() == {4: "tcp://d:1"}


def test_donor_table_caps_and_leases():
    table = DonorTable(max_bytes=100, max_pins=2)
    assert table.fits(100) and not table.fits(101)
    table.add(GlobalPin((b"a", 1), 32, 60, "h1", 0.0, 10.0))
    with pytest.raises(ValueError):
        table.add(GlobalPin((b"a", 1), 32, 1, "h1", 0.0, 10.0))
    assert not table.fits(41)
    table.add(GlobalPin((b"b", 1), 32, 10, "h2", 0.0, 20.0))
    assert table.full() and not table.fits(0) and table.peak_bytes == 70
    assert [p.holder for p in table.expired(15.0)] == ["h1"] and table.pinned_bytes == 10
    assert table.release((b"b", 1)).holder == "h2" and table.release((b"b", 1)) is None
    assert table.pinned_bytes == 0


def test_stats_line_names_every_section():
    stats = GlobalStats(now=0.0)
    for key in (
        "hints",
        "skip_importing",
        "pins_sent",
        "grants_in",
        "declined_stale",
        "loads",
        "decline_pin_cap",
    ):
        stats.add(key)
    stats.sample("pin_rtt_ms", 1.5)
    stats.sample("import_s", 0.8)
    line = stats.report(30.0, "routes held 0")
    for part in (
        "over 30s",
        "hints 1 (skipped [importing 1])",
        "declines [stale 1]",
        "pin RTT p50 1.50 ms",
        "lazy imports 0 (p50 0.80 s",
        "declines [pin_cap 1]",
        "routes held 0",
    ):
        assert part in line, part
    assert "hints 0" in stats.report(60.0, "")


# ---- the service: cross-worker loads ----


def test_cross_worker_load_is_byte_exact_and_releases_the_pin(small_chunks):  # noqa: F811
    with world_of(2) as world2:
        target, donor = world2.workers
        tokens = list(range(500, 500 + 8 * TPB)) + [7]
        donor_pages = cache_sequence(donor, tokens[:-1])
        mapped(world2, 0, 1)
        assert target.service._remote.ready(world2.endpoint(1))
        target.service.on_routed({0: [hinted(42, tokens, world2.endpoint(1))]}, zero)
        assert target.service.gstats.totals["pins_sent"] == 1
        offer = target.service.offer(42, 0)
        assert offer is not None and offer[1] == 8 * TPB and offer[0].donor == -1
        assert target.service.peek(42) == 8 * TPB
        assert target.service.claim(42)
        pages = target_pages(target, 0, 8 * TPB)
        assert load(target.service, 42, 8 * TPB, pages) is None
        peer_load = PeerLoad(42, -1, 0, 8 * TPB, pages)
        assert_byte_exact(world2, target, donor, peer_load, donor_pages)
        assert wait_until(lambda: not donor.service._donor.pins), (
            "the donor closes the pin on RELEASE"
        )
        assert all(h.closed for h in donor.holders.holders)
        t, d = target.service.gstats.totals, donor.service.gstats.totals
        assert t["loads"] == 1 and t["load_tokens"] == 8 * TPB and t["imports"] == 1
        assert (
            d["grants_out"] == 1
            and d["ready_out"] == 1
            and d["releases_in"] >= 1
            and d["exports"] == 1
        )
        assert not target.service.global_routes.live_endpoints()


def test_offer_waits_a_bounded_time_for_a_grant_in_flight(small_chunks):  # noqa: F811
    with world_of(2) as world2:
        target, donor = world2.workers
        tokens = list(range(800, 800 + 6 * TPB)) + [1]
        cache_sequence(donor, tokens[:-1])
        mapped(world2, 0, 1)
        world2.net.held.add(world2.endpoint(1))
        target.service.on_routed({0: [hinted(5, tokens, world2.endpoint(1))]}, zero)
        target.service._gsettings = gfast(offer_wait_s=5.0)
        target.service._wait_budget_s = 5.0
        timer = threading.Timer(0.05, world2.net.release_held)
        timer.start()
        started = time.monotonic()
        offer = target.service.offer(5, 0)
        timer.join()
        assert offer is not None and offer[1] == 6 * TPB
        assert time.monotonic() - started < 4.0, "returned on the grant, not at the end of the wait"
        assert target.service.gstats.totals["offer_waits"] == 1
        target.service.forget(5)


def test_offer_waits_once_per_route_and_within_one_budget_per_round(small_chunks):  # noqa: F811
    with world_of(2) as world2:
        target, donor = world2.workers
        tokens = list(range(850, 850 + 6 * TPB)) + [1]
        cache_sequence(donor, tokens[:-1])
        mapped(world2, 0, 1)
        target.service._gsettings = gfast(offer_wait_s=0.1)
        world2.net.held.add(world2.endpoint(1))
        target.service.on_routed(
            {0: [hinted(5, tokens, world2.endpoint(1)), hinted(6, tokens, world2.endpoint(1))]},
            zero,
        )
        started = time.monotonic()
        assert target.service.offer(5, 0) is None  # waited the round's whole budget
        assert target.service.offer(6, 0) is None  # nothing left of it
        assert target.service.offer(5, 0) is None  # never twice for one route
        assert time.monotonic() - started < 0.5
        assert target.service.gstats.totals["offer_waits"] == 1
        assert target.service.gstats.totals["offer_late"] == 3
        world2.net.release_held()
        target.service.forget(5)
        target.service.forget(6)
        assert wait_until(lambda: not donor.service._donor.pins)


def test_a_late_grant_is_kept_for_a_later_attempt_and_released_when_unused(small_chunks):  # noqa: F811
    with world_of(2) as world2:
        target, donor = world2.workers
        target.service._gsettings = gfast(offer_wait_s=0.0)
        tokens = list(range(900, 900 + 6 * TPB)) + [1]
        cache_sequence(donor, tokens[:-1])
        mapped(world2, 0, 1)
        world2.net.held.add(world2.endpoint(1))
        target.service.on_routed({0: [hinted(6, tokens, world2.endpoint(1))]}, zero)
        assert target.service.offer(6, 0) is None, "no wait: the store's offer stands"
        assert target.service.gstats.totals["offer_late"] == 1
        world2.net.release_held()
        assert wait_until(lambda: target.service.global_routes.granted_end(6) == 6 * TPB)
        assert target.service.offer(6, 0)[1] == 6 * TPB, "the next attempt takes the grant"
        target.service.unclaim(6)
        # Never claimed again: the TTL (phase A's route TTL, from the PIN) gives it back.
        target.service.poll(now=time.monotonic() + 100.0)
        assert wait_until(lambda: not donor.service._donor.pins)
        assert target.service.gstats.totals["released_unused"] >= 1


@pytest.mark.parametrize(
    "case, reason",
    [("cap", "pin_cap"), ("count", "pin_cap"), ("nothing", "stale"), ("short", "short")],
)
def test_donor_declines_and_the_target_sees_it_before_reserving(small_chunks, case, reason):  # noqa: F811
    with world_of(2) as world2:
        target, donor = world2.workers
        tokens = list(range(300, 300 + 6 * TPB)) + [1]
        if case != "nothing":
            cache_sequence(donor, tokens[:-1])
        if case == "cap":
            donor.service._donor.max_bytes = 0
        elif case == "count":
            donor.service._donor.max_pins = 0
        elif case == "short":
            # The donor's match shrank (evicted since the frontend saw it) to what the target's worker holds already.
            donor.holders.match_cap = 2 * TPB
        mapped(world2, 0, 1)
        local = 2 * TPB if case == "short" else 0
        target.service.on_routed(
            {0: [hinted(9, tokens, world2.endpoint(1))]}, lambda rank, rid: local
        )
        assert target.service.offer(9, local) is None
        assert target.service.gstats.totals[f"declined_{reason}"] == 1
        assert donor.service.gstats.totals[f"decline_{reason}"] == 1
        assert not donor.service._donor.pins and all(h.closed for h in donor.holders.holders)
        assert not target.service.claim(9)


def test_a_grant_no_longer_wanted_is_handed_straight_back(small_chunks):  # noqa: F811
    with world_of(2) as world2:
        target, donor = world2.workers
        tokens = list(range(1300, 1300 + 6 * TPB)) + [1]
        cache_sequence(donor, tokens[:-1])
        mapped(world2, 0, 1)
        world2.net.held.add(world2.endpoint(1))
        target.service.on_routed({0: [hinted(11, tokens, world2.endpoint(1))]}, zero)
        target.service.forget(11)  # the request went away before the grant arrived
        world2.net.release_held()
        assert wait_until(lambda: not donor.service._donor.pins)
        assert all(h.closed for h in donor.holders.holders)


def test_skip_reasons_never_send_a_pin(small_chunks):  # noqa: F811
    with world_of(2) as world2:
        target, donor = world2.workers
        tokens = list(range(100, 100 + 6 * TPB)) + [1]
        service = target.service
        own = hinted(1, tokens, world2.endpoint(0))
        lora = hinted(2, tokens, world2.endpoint(1), lora_config=SimpleNamespace(task_id=3))
        short = hinted(3, tokens, world2.endpoint(1), hint_tokens=TPB - 1)
        covered = hinted(4, tokens, world2.endpoint(1))
        service.on_routed(
            {0: [own, lora, short, covered]}, lambda rank, rid: 6 * TPB if rid == 4 else 0
        )
        totals = service.gstats.totals
        assert totals["hints"] == 4 and totals.get("pins_sent", 0) == 0
        assert totals["skip_own_worker"] == 1 and totals["skip_not_routable"] == 1
        assert totals["skip_below_local"] == 2
        assert totals.get("skip_importing", 0) == 0, (
            "an import starts only for a hint that would be used"
        )
        outside = hinted(8, tokens, "tcp://192.168.7.7:41001")
        service.on_routed({0: [outside]}, zero)
        assert totals["skip_not_allowed"] == 1 and totals["hints"] == 5
        light = hinted(7, tokens, world2.endpoint(1))
        light_cls = type("LightExecutorRequest", (), {})
        light_request = light_cls()
        light_request.__dict__.update(vars(light.request))
        del light_request.input_token_ids
        light.request = light_request
        service.on_routed({0: [light]}, zero)
        assert totals["skip_no_prompt"] == 1 and totals["hints"] == 6
        service._gsettings = gfast(max_inflight=0)
        service.on_routed({0: [hinted(5, tokens, world2.endpoint(1))]}, zero)
        assert totals["skip_inflight_cap"] == 1
        assert totals["hints"] == 7
        # A request placed on another rank of the worker is that rank's business.
        service._gsettings = gfast()
        service.on_routed({1: [hinted(6, tokens, world2.endpoint(1))]}, zero)
        assert totals["hints"] == 7


def test_reach_scores_the_hinted_prefix_alike_on_every_rank(small_chunks):  # noqa: F811
    with world_of(2) as world2:
        service = world2.workers[0].service
        tokens = list(range(100, 100 + 10 * TPB)) + [1]
        it = hinted(1, tokens, world2.endpoint(1), hint_tokens=8 * TPB + 3)
        assert service.reach(it, 0, 0) == 8 * TPB
        assert service.reach(it, 8 * TPB, 0) == 8 * TPB, (
            "a worker-wide match as long as the hint keeps phase A's"
        )
        assert service.reach(hinted(2, tokens, world2.endpoint(0)), 0, 0) == 0, (
            "own worker: no cross-worker reach"
        )
        assert service.reach(item(3, tokens), 0, 0) == 0
        long_hint = hinted(4, tokens, world2.endpoint(1), hint_tokens=100 * TPB)
        assert service.reach(long_hint, 0, 0) == 10 * TPB, (
            "never beyond the prompt (a text estimate can be)"
        )
        service._gsettings = gfast(score=False)
        assert service.reach(it, 0, 0) == 0


def test_phase_a_covering_its_own_route_keeps_the_cross_worker_one(small_chunks, monkeypatch):  # noqa: F811
    with world_of(2) as world2:
        target, donor = world2.workers
        tokens = list(range(600, 600 + 8 * TPB)) + [1]
        cache_sequence(donor, tokens[:-1])
        mapped(world2, 0, 1)
        target.service.on_routed({0: [hinted(21, tokens, world2.endpoint(1))]}, zero)
        assert target.service.global_routes.wait_reply(21, 2.0)

        def covered_release(request_id, local_end):
            # Phase A's offer releasing a route its local match covers (it calls self.release_route).
            target.service.release_route(request_id, "released_unused")
            return None

        with monkeypatch.context() as patch:
            patch.setattr(L1PeerService, "offer", lambda self, rid, end: covered_release(rid, end))
            offer = target.service.offer(21, 2 * TPB)
        assert offer is not None and offer[1] == 8 * TPB
        target.service.release_route(21, "store_longer")  # the scheduler's: releases it
        assert wait_until(lambda: not donor.service._donor.pins)


def test_ready_timeout_fails_the_load_and_releases_the_pin(small_chunks):  # noqa: F811
    with world_of(2) as world2:
        target, donor = world2.workers
        donor.events.gate.clear()  # the donor's stream never retires the pages' writes
        target.service._gsettings = gfast(ready_timeout_s=0.2)
        tokens = list(range(700, 700 + 6 * TPB)) + [1]
        cache_sequence(donor, tokens[:-1])
        mapped(world2, 0, 1)
        target.service.on_routed({0: [hinted(31, tokens, world2.endpoint(1))]}, zero)
        offer = target.service.offer(31, 0)
        assert target.service.claim(31)
        error = load(target.service, 31, offer[1], target_pages(target, 0, offer[1]))
        assert isinstance(error, PeerLoadError) and error.reason == "ready_timeout"
        assert wait_until(lambda: not donor.service._donor.pins)
        donor.events.open()


def test_a_load_past_the_copy_window_fails_instead_of_racing_the_lease(small_chunks):  # noqa: F811
    with world_of(2) as world2:
        target, donor = world2.workers
        tokens = list(range(1500, 1500 + 6 * TPB)) + [1]
        cache_sequence(donor, tokens[:-1])
        mapped(world2, 0, 1)
        target.service.on_routed({0: [hinted(32, tokens, world2.endpoint(1))]}, zero)
        offer = target.service.offer(32, 0)
        assert target.service.claim(32)
        target.service.global_routes.get(32).sent_at -= 26.0  # 30 s lease, 5 s margin
        assert wait_until(lambda: target.service.global_routes.loadable(32))
        error = load(target.service, 32, offer[1], target_pages(target, 0, offer[1]))
        assert isinstance(error, PeerLoadError) and error.reason == "lease"


def test_donor_lease_expiry_closes_a_pin_its_target_forgot(small_chunks):  # noqa: F811
    with world_of(2) as world2:
        target, donor = world2.workers
        donor.service._gsettings = gfast(lease_s=0.3, lease_margin_s=0.1)
        tokens = list(range(1700, 1700 + 6 * TPB)) + [1]
        cache_sequence(donor, tokens[:-1])
        mapped(world2, 0, 1)
        world2.net.held.add(world2.endpoint(0))  # the target's RELEASE never comes: it vanished
        channel = target.service._gchannel
        target.service.on_routed({0: [hinted(41, tokens, world2.endpoint(1))]}, zero)
        assert wait_until(lambda: len(donor.service._donor.pins) == 1)
        channel.closed = True
        assert wait_until(lambda: not donor.service._donor.pins, timeout=3.0)
        assert donor.service.gstats.totals["lease_expired"] == 1
        channel.closed = False


def test_a_dead_donor_times_out_and_is_cooled_down(small_chunks):  # noqa: F811
    with world_of(2) as world2:
        target, donor = world2.workers
        tokens = list(range(1900, 1900 + 6 * TPB)) + [1]
        cache_sequence(donor, tokens[:-1])
        mapped(world2, 0, 1)
        donor.service._gchannel.closed = True  # the donor process died
        for rid in (51, 52):
            target.service.on_routed({0: [hinted(rid, tokens, world2.endpoint(1))]}, zero)
            assert target.service.offer(rid, 0) is None
        target.service.poll(now=time.monotonic() + 2.0)
        assert target.service.gstats.totals["timeouts"] == 2
        target.service.on_routed({0: [hinted(53, tokens, world2.endpoint(1))]}, zero)
        assert target.service.gstats.totals["skip_cooldown"] == 1, (
            "two failures in a row: skipped for a while"
        )
        assert wait_until(lambda: world2.endpoint(1) not in target.service._remote._fabric.peers), (
            "a donor given up is unmapped (its mapping would keep its memory allocated)"
        )
        assert target.service.gstats.totals["unmaps"] == 1
        donor.service._gchannel.closed = False


def test_a_restarted_donor_is_never_read_through_the_old_mapping(small_chunks):  # noqa: F811
    with world_of(2) as world2:
        target, donor = world2.workers
        tokens = list(range(1950, 1950 + 6 * TPB)) + [1]
        donor_pages = cache_sequence(donor, tokens[:-1])
        mapped(world2, 0, 1)
        donor.service.incarnation += 2  # a new process answers on the same endpoint
        target.service.on_routed({0: [hinted(54, tokens, world2.endpoint(1))]}, zero)
        assert target.service.offer(54, 0) is None
        assert target.service.gstats.totals["declined_remapped"] == 1
        assert wait_until(lambda: not donor.service._donor.pins), "the pin is handed straight back"
        assert wait_until(lambda: target.service.gstats.totals.get("unmaps") == 1)
        # The next hint maps the new process (its EXPORT carries the new incarnation) and loads from it.
        donor.service._export["incarnation"] = donor.service.incarnation
        target.service.on_routed({0: [hinted(55, tokens, world2.endpoint(1))]}, zero)
        assert target.service.gstats.totals["skip_importing"] == 2
        assert wait_until(lambda: target.service._remote.ready(world2.endpoint(1)))
        target.service.forget(55)
        target.service.on_routed({0: [hinted(56, tokens, world2.endpoint(1))]}, zero)
        offer = target.service.offer(56, 0)
        assert offer is not None and target.service.claim(56)
        pages = target_pages(target, 0, offer[1])
        assert load(target.service, 56, offer[1], pages) is None
        assert_byte_exact(world2, target, donor, PeerLoad(56, -1, 0, offer[1], pages), donor_pages)


def test_a_donor_shutting_down_tells_its_importers_to_unmap(small_chunks):  # noqa: F811
    world = World(2)
    try:
        target, donor = world.workers
        mapped(world, 0, 1)
        assert world.endpoint(1) in target.service._remote._fabric.peers
        donor.service.shutdown(loaders_stopped=True)
        assert wait_until(lambda: world.endpoint(1) not in target.service._remote._fabric.peers)
        assert target.service.gstats.totals["invalidated_gone"] == 1
        tokens = list(range(1970, 1970 + 6 * TPB)) + [1]
        target.service.on_routed({0: [hinted(62, tokens, world.endpoint(1))]}, zero)
        assert target.service.gstats.totals["skip_cooldown"] == 1, (
            "a donor that went away is not re-imported"
        )
    finally:
        target.service.shutdown(loaders_stopped=True)
        world.net.close()


def test_an_idle_mapping_is_unmapped_and_mapped_again_on_the_next_hint(small_chunks):  # noqa: F811
    with world_of(2) as world2:
        target, donor = world2.workers
        mapped(world2, 0, 1)
        target.service._remote._settings = gfast(idle_unmap_s=0.05)
        target.service._remote._peers[world2.endpoint(1)].used -= 1.0
        with target.service._remote._cond:
            target.service._remote._cond.notify_all()
        assert wait_until(lambda: world2.endpoint(1) not in target.service._remote._fabric.peers)
        assert target.service.gstats.totals["invalidated_idle"] == 1
        tokens = list(range(1980, 1980 + 6 * TPB)) + [1]
        target.service._remote._settings = gfast()
        target.service.on_routed({0: [hinted(63, tokens, world2.endpoint(1))]}, zero)
        assert target.service.gstats.totals["skip_importing"] == 2
        assert wait_until(lambda: target.service._remote.ready(world2.endpoint(1)))
        target.service.forget(63)


def test_pins_wait_for_the_executors_scheduling_and_warm_up(small_chunks):  # noqa: F811
    with world_of(2) as world2:
        target, donor = world2.workers
        tokens = list(range(1960, 1960 + 6 * TPB)) + [1]
        cache_sequence(donor, tokens[:-1])
        mapped(world2, 0, 1)
        donor.service._gsettings = gfast(grant_timeout_s=0.4)
        # The donor's executor schedules for longer than the pin may wait: declined busy (not a timeout, so the
        # target does not count it against the donor).
        donor.service.hold_scheduling_gate(True)
        target.service.on_routed({0: [hinted(57, tokens, world2.endpoint(1))]}, zero)
        assert target.service.global_routes.wait_reply(57, 2.0)
        assert target.service.gstats.totals["declined_busy"] == 1
        target.service.forget(57)
        # A short scheduling pass only delays the pin; its release wakes the pin thread.
        target.service.on_routed({0: [hinted(58, tokens, world2.endpoint(1))]}, zero)
        time.sleep(0.05)
        assert target.service.global_routes.pending(58) is not None
        donor.service.hold_scheduling_gate(False)
        assert target.service.global_routes.wait_reply(58, 2.0)
        assert target.service.offer(58, 0) is not None
        # Meanwhile a RELEASE never waits behind a PIN held up by the gate.
        donor.service.hold_scheduling_gate(True)
        target.service.on_routed({0: [hinted(61, tokens, world2.endpoint(1))]}, zero)
        target.service.forget(58)
        assert wait_until(lambda: not donor.service._donor.pins, timeout=0.15), (
            "released while 61 waits"
        )
        donor.service.hold_scheduling_gate(False)
        assert target.service.global_routes.wait_reply(61, 2.0)
        target.service.forget(61)
        assert target.service._remote._peers[world2.endpoint(1)].failures == 0

        def capturing():
            raise StreamCapturing("capturing")

        donor.service._event_factory = capturing
        target.service.on_routed({0: [hinted(59, tokens, world2.endpoint(1))]}, zero)
        assert target.service.offer(59, 0) is None
        assert target.service.gstats.totals["declined_busy"] == 2
        donor.service._event_factory = donor.events.make
        donor.service._serving = False  # before its first routing round (warm-up)
        target.service.on_routed({0: [hinted(60, tokens, world2.endpoint(1))]}, zero)
        assert target.service.offer(60, 0) is None
        assert target.service.gstats.totals["declined_warming"] == 1
        assert wait_until(lambda: not donor.service._donor.pins)


def test_a_donor_that_does_not_export_is_cooled_down(small_chunks):  # noqa: F811
    with world_of(2) as world2:
        target, donor = world2.workers
        target.service._remote._settings = gfast(import_timeout_s=0.2)
        donor.service._gchannel.closed = True
        tokens = list(range(2100, 2100 + 6 * TPB)) + [1]
        target.service.on_routed({0: [hinted(61, tokens, world2.endpoint(1))]}, zero)
        assert wait_until(lambda: target.service.gstats.totals.get("import_failures") == 1)
        target.service.on_routed({0: [hinted(62, tokens, world2.endpoint(1))]}, zero)
        assert target.service.gstats.totals["skip_cooldown"] == 1
        donor.service._gchannel.closed = False


def test_lazy_import_maps_each_donor_once_and_only_on_use(small_chunks):  # noqa: F811
    world = World(3)
    try:
        target = world.workers[0]
        assert not target.service._remote._peers, "nothing is imported at start-up"
        mapped(world, 0, 2)
        assert target.service._remote.ready(world.endpoint(2))
        assert not target.service._remote.ready(world.endpoint(1))
        tokens = list(range(2300, 2300 + 6 * TPB)) + [1]
        cache_sequence(world.workers[2], tokens[:-1])
        for rid in (71, 72):
            target.service.on_routed({0: [hinted(rid, tokens, world.endpoint(2))]}, zero)
            target.service.forget(rid)
        assert target.service.gstats.totals["imports"] == 1
        assert world.workers[2].service.gstats.totals["exports"] == 1
    finally:
        world.close()


def test_shutdown_stops_every_thread_closes_pins_and_unmaps(small_chunks):  # noqa: F811
    world = World(2)
    target, donor = world.workers
    tokens = list(range(2500, 2500 + 6 * TPB)) + [1]
    cache_sequence(donor, tokens[:-1])
    mapped(world, 0, 1)
    donor.events.gate.clear()
    target.service.on_routed({0: [hinted(81, tokens, world.endpoint(1))]}, zero)
    offer = target.service.offer(81, 0)
    assert target.service.claim(81)
    done = threading.Event()
    errors = []
    target.service.submit(
        PeerLoad(81, -1, 0, offer[1], target_pages(target, 0, offer[1])),
        None,
        lambda e: (errors.append(e), done.set()),
    )
    before = {t.name for t in threading.enumerate()}
    assert {
        "kv-l1-global-load",
        "kv-l1-global-pin",
        "kv-l1-global-ready",
        "kv-l1-global-import",
    } <= before
    target.service.shutdown(loaders_stopped=True)
    assert done.wait(5) and errors[0].reason == "shutdown", "a waiting load fails at once"
    assert not target.service._remote._fabric.peers, "the donor's pools are unmapped"
    donor.events.open()
    donor.service.shutdown(loaders_stopped=True)
    assert all(h.closed for h in donor.holders.holders)
    assert not donor.service._donor.pins
    world.net.close()
    names = {t.name for t in threading.enumerate() if t.is_alive()}
    assert not names & {
        "kv-l1-global-load",
        "kv-l1-global-pin",
        "kv-l1-global-ready",
        "kv-l1-global-import",
    }
    target.service.shutdown()  # idempotent
    assert target.service.offer(1, 0) is None and target.service.enabled is False


def test_start_global_is_all_or_nothing_across_the_workers_ranks(small_chunks):  # noqa: F811
    memory = FakeMemory()
    net = FakeNet()
    bus = FakeBus(2)
    services = []
    for r in range(2):
        rank = make_rank(r, memory, num_slots=24)
        rank.fabric = PeerFabric(rank.driver, r, rank.layout, rank.pools)
        services.append(
            (
                rank,
                L1GlobalService(
                    channel=bus.endpoint(r),
                    fabric=rank.fabric,
                    holders=FakeHolders(),
                    settings=fast(),
                    layout=rank.layout,
                    copier=FakeCopier(memory),
                    stream_factory=lambda: 0x5,
                ),
            )
        )

    def broken(**kwargs):
        raise OSError("address in use")

    results = [None, None]

    def start(i):
        rank, service = services[i]
        results[i] = service.start_global(
            gfast(),
            channel_factory=net.factory if i == 0 else broken,
            remote_fabric_factory=lambda: None,
            event_factory=EventGate().make,
            host_resolver=lambda host: "10.0.0.2",
            thread_init=lambda: None,
        )

    threads = [threading.Thread(target=start, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert results == [False, False]
    assert all(not s.global_on for _, s in services)
    assert all(c.closed for c in net.channels.values()), (
        "the rank that bound closes its channel again"
    )
    net.close()


def test_the_global_entry_builds_the_global_class_through_phase_as_start(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.connectors.l1_peer import service as service_module

    monkeypatch.setenv("TRTLLM_KV_L1_PEER", "1")
    monkeypatch.delenv(gs.GLOBAL_ENV, raising=False)
    built = {}

    def fake_create(*, service_cls, **kwargs):
        built["cls"] = service_cls
        return None

    monkeypatch.setattr(service_module, "maybe_create_l1_peer_service", fake_create)
    from tensorrt_llm._torch.pyexecutor.connectors.l1_peer import global_service

    monkeypatch.setattr(global_service, "maybe_create_l1_peer_service", fake_create)
    assert global_service.maybe_create_l1_global_service(kv_cache_manager=None, layout=None) is None
    assert built["cls"] is L1GlobalService
    import inspect

    assert inspect.signature(service_module.L1PeerService.create).parameters.keys() >= {
        "layout",
        "pools",
    }


# ---- the real side channel ----


def test_zmq_channel_round_trip_drop_malformed_and_close():
    zmq = pytest.importorskip("zmq")
    from tensorrt_llm._torch.pyexecutor.connectors.l1_peer.global_channel import (
        ZmqChannel,
        advertised_host,
    )

    got_requests, got_replies, failures = [], [], []
    donor = ZmqChannel(
        host="127.0.0.1",
        on_request=lambda ident, msg: (
            got_requests.append(msg),
            donor.reply(ident, [READY, msg[1]]),
        ),
        on_reply=lambda ep, msg: None,
    )
    target = ZmqChannel(
        host="127.0.0.1",
        on_request=lambda ident, msg: None,
        on_reply=lambda ep, msg: got_replies.append((ep, msg)),
        on_send_failure=lambda ep, msg: failures.append(ep),
    )
    try:
        donor.start()
        target.start()
        assert donor.endpoint.startswith("tcp://127.0.0.1:")
        target.send(donor.endpoint, [RELEASE, 3])
        target.send(donor.endpoint, lambda: [RELEASE, 4])  # built on the I/O thread
        assert wait_until(lambda: len(got_replies) == 2)
        assert got_requests == [[RELEASE, 3], [RELEASE, 4]]
        assert got_replies == [(donor.endpoint, [READY, 3]), (donor.endpoint, [READY, 4])]
        # A malformed message is counted and dropped; the channel keeps working.
        raw = zmq.Context.instance().socket(zmq.DEALER)
        raw.setsockopt(zmq.LINGER, 0)
        raw.connect(donor.endpoint)
        raw.send(b"\xc1not msgpack")
        raw.send(msgpack.packb(["?", 1]))
        assert wait_until(lambda: donor.bad_messages == 2)
        raw.close()
        target.send(donor.endpoint, [RELEASE, 5])
        assert wait_until(lambda: len(got_replies) == 3)
        # A message that cannot be built is a failed send, reported with the destination.
        target.send(donor.endpoint, lambda: 1 / 0)
        assert wait_until(lambda: failures == [donor.endpoint])
        # Nobody listens there: the send queues, it never blocks the caller.
        started = time.monotonic()
        target.send("tcp://127.0.0.1:1", [RELEASE, 6])
        assert time.monotonic() - started < 0.1
    finally:
        assert target.close() and donor.close()
    assert advertised_host("127.0.0.1") == "127.0.0.1"
    assert advertised_host("lo") == "127.0.0.1"  # an interface name
    assert advertised_host("")  # host-dependent; must resolve to something


def test_end_to_end_over_the_real_zmq_channel(small_chunks):  # noqa: F811
    pytest.importorskip("zmq")
    from tensorrt_llm._torch.pyexecutor.connectors.l1_peer.global_channel import ZmqChannel

    world = World(2, start=False)
    try:
        for r in world.workers:
            assert world.start(r, gfast(), channel_factory=ZmqChannel, host="127.0.0.1")
        assert world.workers[0].service.endpoints[0].startswith("tcp://127.0.0.1:")
        target, donor = world.workers
        tokens = list(range(3100, 3100 + 8 * TPB)) + [7]
        donor_pages = cache_sequence(donor, tokens[:-1])
        endpoint = donor.service.endpoints[0]
        target.service.on_routed({0: [hinted(1, tokens, endpoint)]}, zero)
        assert wait_until(lambda: target.service._remote.ready(endpoint))
        target.service.forget(1)
        target.service.on_routed({0: [hinted(2, tokens, endpoint)]}, zero)
        offer = target.service.offer(2, 0)
        assert offer is not None and offer[1] == 8 * TPB
        assert target.service.claim(2)
        pages = target_pages(target, 0, 8 * TPB)
        assert load(target.service, 2, 8 * TPB, pages) is None
        assert_byte_exact(world, target, donor, PeerLoad(2, -1, 0, 8 * TPB, pages), donor_pages)
        assert wait_until(lambda: not donor.service._donor.pins)
    finally:
        for r in world.workers:
            r.service.shutdown(loaders_stopped=True)
        world.net.close()

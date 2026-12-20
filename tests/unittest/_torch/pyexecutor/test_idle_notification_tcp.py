# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for the TCP pin (each end's card, NIQL's verdict for the pair, the bound channels) and the
measure that keeps the faster of a pair's RDMA and TCP channels."""

import errno
import os
import re
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

# _socket_paths_allowed and _own_retained_lists are autouse fixtures: importing them applies them here.
from _torch.pyexecutor.idle_notification_test_utils import (  # noqa: F401
    _RANK,
    _card,
    _endpoint,
    _fake_zmq_queue,
    _FakeNiql,
    _helper_or_skip,
    _log_levels,
    _measured,
    _niql_tcp_pairs,
    _own_retained_lists,
    _remote_executor,
    _remote_library_or_skip,
    _run_ranks,
    _socket_paths_allowed,
    _ThreadWorld,
    _topology,
    _use_fake_niql,
)

from tensorrt_llm._torch.pyexecutor import remote_wake as _remote_wake
from tensorrt_llm._torch.pyexecutor.idle_notification_runtime import IdleNotificationRuntime

pytestmark = pytest.mark.cpu_only


def _pin_choice(
    pin=1,
    why="ok",
    end="both ends",
    off_card=False,
    src="",
    dst="",
    note="",
    measure=False,
    gap_ns=6_000_000,
):
    from tensorrt_llm._torch.pyexecutor import remote_wake

    return remote_wake.PairChoice(
        measure=measure,
        pin=pin,
        why=why,
        end=end,
        off_card=off_card,
        src_bind=src,
        dst_bind=dst,
        note=note,
        line=f"niql pair host0 -> host1: T7 (rack unknown): tcp 127.0.0.1 (mlx5_0), {note}",
        measure_gap_ns=gap_ns if measure else 0,
    )


# The plane-crossing case: each end's card is on ib_p1r1, while its subnet's first route leaves by
# ib_p2r1, the same rail's other plane. NIQL's gates hold, and it pins both ends to their cards.
_PINNED = dict(
    pin=1,
    src="ib_p1r1",
    dst="ib_p1r1",
    note="pinned: the source to ib_p1r1, the destination to ib_p1r1",
)


def _run_pin_pair(
    monkeypatch,
    choice,
    *,
    vrf="",
    leader_vrf=None,
    describe=None,
    followers=None,
    rails=None,
    pins=None,
    egress=None,
    no_ports=(),
    ipoib=False,
):
    """A leader and remote followers on TCP channels (the fake NIQL); by default one follower, both
    on ``mlx5_0``.

    ``followers`` maps each follower's rank to its card and netdev, and ``rails`` lists the
    leader's cards (device, netdev, address), one per rail. Every card is in ``vrf``, or the
    leader's in ``leader_vrf`` where it is given, or in its own VRF where its entry names one (a
    follower's third field, a rail's fourth). NIQL's descriptions (``describe``:
    (rank, device) or rank -> Endpoint, OSError, or a function of the ``local_ip`` asked for;
    by default each card above) and its verdict
    (``choice``: a PairChoice, or a function of the two endpoints) are stubbed and recorded.
    ``pins``: each rank's pin outcome as NIQL reports it (``_FakeNiql``'s). ``egress`` stands in
    for the leader's route screen (``remote_wake.refused_egress``; by default it refuses nothing).
    ``no_ports``: ranks whose listeners report no port. With ``ipoib``, the leader's cards'
    GIDs name no IPv4 address and no VRF, as an InfiniBand card's: its socket address and the VRF
    that holds it come from NIQL's description of the card's port.
    Returns a namespace with the transports, the first notice's result (``None`` where the group
    keeps the existing wait), every TCP channel's ``(rank, bind device, domain address)`` in the
    order they opened, every TCP domain's ``(rank, card, address)`` (the card it names: device and
    port), each channel's ``(rank, pinned)`` (NIQL's pin flag) and ``(rank, strict)``, the ranks
    that dialed the plain listener after a failed pin (``plain_dials``), the verdict's calls (rank,
    source bytes, destination bytes), the descriptions, the pin lines, the route and inactive
    lines, and the collectives.
    """
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    _fake_zmq_queue(monkeypatch, Mock(side_effect=AssertionError("ZeroMqQueue used")))
    fabric = _FakeNiql(pins=pins, no_ports=no_ports)
    _use_fake_niql(monkeypatch, fabric)
    followers = followers or {1: ("mlx5_0", "ib_p1r1")}
    rails = rails or [("mlx5_0", "ib_p1r1", "127.0.0.1")]
    leader_vrf = vrf if leader_vrf is None else leader_vrf
    rail_vrf = [rail[3] if len(rail) > 3 else leader_vrf for rail in rails]
    follower_vrf = {rank: entry[2] if len(entry) > 2 else vrf for rank, entry in followers.items()}
    cards = [
        _card(
            device,
            link="ib",
            vrf="" if ipoib else rail_vrf[k],
            address="fe80::1" if ipoib else address,
            netdevs=(netdev,),
            tier=1 if k == 0 else 0,
        )
        for k, (device, netdev, address, *_) in enumerate(rails)
    ]
    monkeypatch.setattr(
        remote_wake, "topology", lambda *args, **kwargs: _topology(*cards, choice=rails[0][0])
    )
    monkeypatch.setattr(remote_wake, "refused_egress", egress or Mock(return_value=None))
    if describe is None:
        describe = {
            (0, device): _endpoint("host0", device, netdev, address, vrf=rail_vrf[k])
            for k, (device, netdev, address, *_) in enumerate(rails)
        }
        for rank, (device, netdev, *_) in followers.items():
            describe[(rank, device)] = _endpoint(
                f"host{rank}", device, netdev, "127.0.0.1", vrf=follower_vrf[rank]
            )
    described = []

    def fake_describe(gpu_pci, device, **kwargs):
        described.append((_RANK.value, device))
        found = describe.get((_RANK.value, device), describe.get(_RANK.value))
        if isinstance(found, Exception):
            raise found
        # A function stands for a card that holds several addresses: it gets local_ip.
        return found(kwargs.get("local_ip")) if callable(found) else found

    monkeypatch.setattr(remote_wake, "describe", fake_describe)
    verdicts = []

    def fake_choice(source, destination):
        verdicts.append((_RANK.value, source.data, destination.data))
        return choice(source, destination) if callable(choice) else choice

    monkeypatch.setattr(remote_wake, "pair_choice", fake_choice)
    log = _log_levels(monkeypatch)
    size = 1 + len(followers)
    world = _ThreadWorld(size)
    tiers = [runtime.WakeTier.REMOTE] * size

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(
            comm,
            "127.0.0.1" if rank else None,
            tiers,
            None,
            remote=("tcp",),
            card=(followers[rank][0], "ib", follower_vrf[rank], 1) if rank else None,
        )
        executor = _remote_executor(rank)
        with worker.worker(executor):
            notification = executor.request_broadcaster.idle_notification
            if notification is None:
                return worker.remote_transport, None
            result = notification.count(
                rank,
                [],
                lambda count: comm.bcast(count),
                (lambda: ["request"]) if rank == 0 else None,
            )
        return worker.remote_transport, result

    results = _run_ranks(size, run)

    def logged(start):
        return [
            (name, args[0])
            for name, args, _ in log.mock_calls
            if name in ("info", "debug") and str(args[0]).startswith(start)
        ]

    lines = logged("MPI idle notification TCP pin")
    return SimpleNamespace(
        results=results,
        binds=[
            (channel.domain.rank, channel.bind_device, channel.domain.address)
            for channel in fabric.channels
            if channel.tcp
        ],
        domains=[(domain.rank, domain.card, domain.address) for domain in fabric.tcp_domains],
        pinned=[
            (channel.domain.rank, channel.pinned) for channel in fabric.channels if channel.tcp
        ],
        strict=[
            (channel.domain.rank, channel.strict) for channel in fabric.channels if channel.tcp
        ],
        plain_dials=fabric.plain_dials,
        verdicts=verdicts,
        described=described,
        lines=lines,
        routes=logged("MPI idle notification TCP route"),
        inactive=logged("MPI idle notification inactive"),
        kinds=world.kinds,
    )


def _from_the_front_end(local, oif):
    """The front end's refusal of a route through ``ib_p1r1`` asked without a source, else None.

    That route names the front end's address as its preferred source, which a lookup without a
    source takes; a socket bound to the card's address and ``ib_p1r1`` never sends from it.
    """
    return "default-route on front0" if oif == "ib_p1r1" and local is None else None


def test_a_pinned_pair_takes_one_verdict_and_opens_both_ends_on_their_cards(monkeypatch) -> None:
    """Two planes of a rail in one subnet: each card's subnet routes out of the other plane's port
    first. Both ends describe their cards, take the same verdict from the same two descriptors, and
    open their TCP channels with their cards' devices to bind: the follower's, then the leader's,
    which also binds its card's address. NIQL then reports the pair pinned at both ends. The
    leader screens the pinned listener as its socket binds, from the card's address through the
    pin's device, so a route there whose preferred source is the front end's address does not
    unpin the pair. Fail-before (that route): the pinned listener was screened with no source, so
    from the front end, and the pair was dialed unpinned."""
    egress = Mock(
        side_effect=lambda peer, local=None, allow_frontend=False, *, port=0, oif=None: (
            _from_the_front_end(local, oif)
        )
    )
    run = _run_pin_pair(monkeypatch, _pin_choice(**_PINNED), egress=egress)
    assert [transport for transport, _ in run.results] == ["tcp", "tcp"]
    assert run.results[0][1] == (["request"], 1)
    assert run.described == [(1, "mlx5_0"), (0, "mlx5_0")]
    # One verdict: the leader's descriptor and the follower's, the same bytes at both ends.
    (leader, *pair), (follower, *seen) = sorted(run.verdicts, key=lambda call: call[0])
    assert (leader, follower) == (0, 1) and pair == seen
    assert pair[0] != pair[1]
    assert run.binds == [(1, "ib_p1r1", "127.0.0.1"), (0, "ib_p1r1", "127.0.0.1")]
    # Both ends tell NIQL the pair pins.
    assert run.pinned == [(1, True), (0, True)]
    line = _pin_choice(**_PINNED).line
    assert sorted(run.lines) == [
        ("debug", f"MPI idle notification TCP pin at rank 1: pinned; {line}"),
        ("debug", f"MPI idle notification TCP pin for rank 1: pinned; {line}"),
    ]
    # The early screen, then each listener by its port: the pinned one from the card's address.
    assert [(call.args, call.kwargs) for call in egress.call_args_list] == _port_screens(None)
    # The setup's collectives are the same as without the pin.
    setup = ["gather", "bcast", "gather", "scatter", "allgather", "allgather"]
    assert all(kinds[: len(setup)] == setup for kinds in run.kinds)


@pytest.mark.parametrize(
    "outcome",
    [
        {0: (-1, "eperm"), 1: (-1, "peer")},
        {0: (-1, "peer"), 1: (-1, "eperm")},
        {0: (-1, "connect"), 1: (-1, "peer")},
    ],
    ids=["leader_refused", "follower_refused", "pinned_connect"],
)
def test_a_pin_that_fails_at_setup_leaves_the_pair_unpinned_and_says_why(
    monkeypatch, outcome
) -> None:
    """The verdict pins, but NIQL's pinned path fails at setup (a refused bind at an end, or a
    pinned connect that does not complete): NIQL connects the pair on its plain path, never half
    pinned, and both ends log its reason at INFO."""
    run = _run_pin_pair(monkeypatch, _pin_choice(**_PINNED), pins=outcome)
    assert [transport for transport, _ in run.results] == ["tcp", "tcp"]
    assert run.results[0][1] == (["request"], 1)
    # Both ends asked for the pin.
    assert run.binds == [(1, "ib_p1r1", "127.0.0.1"), (0, "ib_p1r1", "127.0.0.1")]
    assert run.pinned == [(1, True), (0, True)]
    line = _pin_choice(**_PINNED).line
    assert sorted(run.lines) == sorted(
        [
            (
                "info",
                f"MPI idle notification TCP pin for rank 1: unpinned (fell back: {outcome[0][1]}); "
                f"{line}",
            ),
            (
                "info",
                f"MPI idle notification TCP pin at rank 1: unpinned (fell back: {outcome[1][1]}); "
                f"{line}",
            ),
        ]
    )


def _plain_route_refused(peer, local=None, allow_frontend=False, *, port=0, oif=None):
    """The leader's screen where the main table's route to a follower leaves by the front end's
    default route, while the route through ``ib_p1r1`` (the pinned card's device) does not from
    the card's address, which the pinned socket binds. That route names the front end's address
    as its preferred source, so asked without a source, it is judged from front0."""
    return None if oif == "ib_p1r1" and local is not None else "default-route on front0"


@pytest.mark.parametrize(
    "outcome, failure",
    [
        (None, None),
        ({0: (-1, "connect"), 1: (-1, "peer")}, "its pinned connect failed (ECONNREFUSED)"),
        ({0: (1, "ok"), 1: (-1, "peer")}, "its pin fell back (peer)"),
    ],
    ids=["pinned", "pinned_connect_failed", "fell_back_at_the_follower"],
)
def test_a_pinned_pair_whose_plain_route_is_refused_is_served_only_pinned(
    monkeypatch, outcome, failure
) -> None:
    """The main table's route to the follower leaves by a never device, but NIQL's verdict pins the
    pair to its cards. The leader judges the pinned route instead (the kernel's TCP route through
    the pin's device, from the card's address that the pinned socket binds, though the route
    names the front end's address as its preferred source) and keeps the pair, which may then use
    only that path, so the leader dials it strict: where the pinned connection fails, the connect
    fails and no plain dial is made. Where NIQL reports the pair unpinned at the follower, the
    pair fails too. With no other transport the group keeps the existing wait. Fail-before: the
    leader's dial fell back to the refused plain route, and only the pin check after it failed
    the pair; then the pinned route was asked with no source, judged from the front end, and the
    pair was refused."""
    screen = Mock(side_effect=_plain_route_refused)
    run = _run_pin_pair(monkeypatch, _pin_choice(**_PINNED), pins=outcome, egress=screen)
    # Only the dialing end is strict, and no end ever dials the plain listener.
    assert run.strict == [(1, False), (0, True)]
    assert run.plain_dials == []
    # The early screens, then the pinned listener's own port through the pin's device: the pinned
    # route's from the card's address.
    assert [(call.args, call.kwargs) for call in screen.call_args_list] == [
        (("127.0.0.1", None, False), {}),
        (("127.0.0.1", "127.0.0.1", False), {"oif": "ib_p1r1"}),
        (("127.0.0.1", "127.0.0.1", False), {"oif": "ib_p1r1", "port": 50001}),
    ]
    # Both ends asked for the pin, the leader with its card's address.
    assert run.binds == [(1, "ib_p1r1", "127.0.0.1"), (0, "ib_p1r1", "127.0.0.1")]
    assert run.routes == [
        (
            "info",
            "MPI idle notification TCP route for rank 1: the main table's route is a never path "
            "(default-route on front0), the pinned route through ib_p1r1 is not; the pair is "
            "served only while it stays pinned",
        )
    ]
    if failure is None:
        assert [transport for transport, _ in run.results] == ["tcp", "tcp"]
        assert run.results[0][1] == (["request"], 1)
        assert run.inactive == []
    else:
        assert run.results == [(None, None), (None, None)]
        line = (
            "MPI idle notification inactive (auto): remote follower 1 has neither RDMA nor a "
            f"socket (tcp: {failure}, and the leader's path to it is a never path "
            "(default-route on front0)); keeping existing wait"
        )
        assert run.inactive == [("info", line)] * 2


_UNPINNED = dict(pin=0, why="off", end="the source", note="unpinned")


@pytest.mark.parametrize(
    "choice, screen, no_ports, why",
    [
        (
            _UNPINNED,
            lambda peer, local=None, allow_frontend=False, *, port=0, oif=None: (
                "storage on ib_p1r1" if port == 40001 else None
            ),
            (),
            "by the port it listens on (storage on ib_p1r1)",
        ),
        (
            _PINNED,
            lambda peer, local=None, allow_frontend=False, *, port=0, oif=None: (
                "default-route on front0"
                if oif is None
                else ("storage on ib_p1r1" if port == 50001 else None)
            ),
            (),
            "by the port it listens on (storage on ib_p1r1)",
        ),
        (
            _UNPINNED,
            lambda peer, local=None, allow_frontend=False, *, port=0, oif=None: None,
            (1,),
            "(its listener's port is unknown)",
        ),
    ],
    ids=["plain", "strict", "no_port"],
)
def test_the_leader_screens_its_dial_by_the_port_the_listener_took(
    monkeypatch, choice, screen, no_ports, why
) -> None:
    """The early screen runs before the follower's socket has a port, so its route lookup carries
    none, and a policy rule that routes by destination port could still send the connection out
    a never device. So the leader screens the listener it would dial again with the port that
    listener took, before it dials: the plain one, or for a pair that may use only its pinned
    path, the pinned one through the pin's device. A listener whose port is unknown is refused.
    Each case refuses the pair before any dial. Fail-before: the portless screen passed (for the
    strict case, the pinned route's portless screen) and the leader dialed the follower."""
    run = _run_pin_pair(
        monkeypatch, _pin_choice(**choice), egress=Mock(side_effect=screen), no_ports=no_ports
    )
    assert run.results == [(None, None), (None, None)]
    # The follower opened its listening channel; the leader opened no channel and dialed nothing.
    assert [bind[0] for bind in run.binds] == [1]
    assert run.plain_dials == []
    line = (
        "MPI idle notification inactive (auto): remote follower 1 has neither RDMA nor a socket "
        f"(tcp: the leader's path to it is a never path {why}); keeping existing wait"
    )
    assert run.inactive == [("info", line)] * 2


@pytest.mark.parametrize(
    "choice, pinned_route",
    [
        (_pin_choice(pin=0, why="off", end="the source", note="unpinned"), None),
        (_pin_choice(**_PINNED), "storage on ib_p1r1"),
    ],
    ids=["unpinned", "pinned_route_refused"],
)
def test_a_refused_plain_route_still_refuses_a_pair_the_pin_does_not_clear(
    monkeypatch, choice, pinned_route
) -> None:
    """Where the verdict does not pin the pair, or the pinned route is refused too, the main table's
    refusal stands once the follower's listeners have their ports: the route by each port the
    leader would dial is refused too, so the leader opens no channel and the group keeps the
    existing wait."""

    def screen(peer, local=None, allow_frontend=False, *, port=0, oif=None):
        return pinned_route if oif else "default-route on front0"

    run = _run_pin_pair(monkeypatch, choice, egress=Mock(side_effect=screen))
    assert run.results == [(None, None), (None, None)]
    # The follower opened its listening channel; the leader opened no channel and dialed nothing.
    assert [bind[0] for bind in run.binds] == [1]
    assert run.plain_dials == []
    assert run.routes == [
        (
            "info",
            "MPI idle notification TCP route for rank 1: the route without a port is a never path "
            "(default-route on front0); the leader screens its listeners by their ports",
        )
    ]
    line = (
        "MPI idle notification inactive (auto): remote follower 1 has neither RDMA nor a socket "
        "(tcp: the leader's path to it is a never path by the port it listens on "
        "(default-route on front0)); keeping existing wait"
    )
    assert run.inactive == [("info", line)] * 2


# A pair whose leader's card is in a VRF and whose follower's is not: NIQL pins the leader's end by
# its VRF, with no device to bind, and the follower's to its card's device.
_LEADER_VRF_PINNED = dict(
    pin=1, dst="ib_p1r1", note="pinned: the source by its VRF, the destination to ib_p1r1"
)


def _port_screens(vrf):
    """The leader's route screens of one follower (``refused_egress``'s calls): the early one, then
    each listener by the port it took. Inside the leader's ``vrf`` each is bound to its card's
    address there, the pinned one too, as NIQL dials it; without one, the plain listener's leave
    the source to the main table, and the pinned listener's binds the card's address and the
    pin's device."""
    if not vrf:
        return [
            (("127.0.0.1", None, False), {}),
            (("127.0.0.1", None, False), {"port": 40001}),
            (("127.0.0.1", "127.0.0.1", False), {"oif": "ib_p1r1", "port": 50001}),
        ]
    bound = ("127.0.0.1", "127.0.0.1", False)
    return [
        (bound, {"oif": vrf}),
        (bound, {"oif": vrf, "port": 40001}),
        (bound, {"oif": vrf, "port": 50001}),
    ]


@pytest.mark.parametrize("leader_vrf", [None, "vrf_r1"], ids=["device", "vrf"])
def test_a_pinned_listener_refused_by_its_port_is_dialed_unpinned(monkeypatch, leader_vrf) -> None:
    """A pair that may fall back to its plain path, whose plain listener's route passes by its port
    and whose pinned listener's does not (a policy rule by destination port), is dialed on its
    plain listener alone, from the source that listener's screen judged: none, so the main table
    picks it, or the card's address inside its VRF where a VRF holds the leader's card (the VRF
    pins the leader's end, and the follower's end is pinned to its device). NIQL would otherwise
    dial the pinned one first, and fail. A device pin's listener is screened from the card's
    address that its socket binds, though the route through ``ib_p1r1`` names the front end's
    address as its preferred source. Fail-before: the leader's channel bound its card's address,
    a source no screen judged (a policy rule by source could steer it); with the leader's VRF, the
    pinned listener was never screened, and the leader's channel stayed pinned; with a device
    pin, the pinned listener was screened with no source, so from the front end."""

    def screen(peer, local=None, allow_frontend=False, *, port=0, oif=None):
        if oif is not None and port == 50001:
            return "storage on ib_p2r1"
        return _from_the_front_end(local, oif)

    egress = Mock(side_effect=screen)
    choice = _pin_choice(**(_LEADER_VRF_PINNED if leader_vrf else _PINNED))
    run = _run_pin_pair(monkeypatch, choice, leader_vrf=leader_vrf, egress=egress)
    assert [transport for transport, _ in run.results] == ["tcp", "tcp"]
    assert run.results[0][1] == (["request"], 1)
    # The follower still offers its pinned listener; the leader's channel binds no device, and its
    # card's address only inside its VRF.
    bound = "127.0.0.1" if leader_vrf else None
    assert run.binds == [(1, "ib_p1r1", "127.0.0.1"), (0, None, bound)]
    assert run.pinned == [(1, True), (0, False)]
    assert run.plain_dials == []
    assert [(call.args, call.kwargs) for call in egress.call_args_list] == _port_screens(leader_vrf)
    assert run.routes == [
        (
            "info",
            "MPI idle notification TCP route for rank 1: the pinned listener's route: storage on "
            "ib_p2r1; the leader dials its plain listener alone",
        )
    ]


@pytest.mark.parametrize("leader_vrf", [None, "vrf_r1"], ids=["device", "vrf"])
def test_a_plain_listener_refused_by_its_port_is_dialed_pinned_only(
    monkeypatch, leader_vrf
) -> None:
    """The mirror of the case above: the plain listener's route is refused by the port it took (a
    policy rule by destination port), and the pinned listener's route through the pin's device,
    from the card's address that its socket binds (the route's preferred source is the front
    end's address), or inside the VRF that pins the leader's end, is not. As for a refused
    main-table route, the leader dials the pinned listener alone, strict, and the pair is served
    only while it stays pinned. Fail-before: the refused plain listener refused the whole pair, and
    with no other transport the group kept the existing wait (with the leader's VRF too, whose
    pinned listener was never screened, and with a device pin, whose pinned listener was screened
    with no source, so from the front end)."""

    def screen(peer, local=None, allow_frontend=False, *, port=0, oif=None):
        return "storage on ib_p2r1" if port == 40001 else _from_the_front_end(local, oif)

    egress = Mock(side_effect=screen)
    choice = _pin_choice(**(_LEADER_VRF_PINNED if leader_vrf else _PINNED))
    run = _run_pin_pair(monkeypatch, choice, leader_vrf=leader_vrf, egress=egress)
    assert [transport for transport, _ in run.results] == ["tcp", "tcp"]
    assert run.results[0][1] == (["request"], 1)
    # Only the dialing end is strict, on the pin's device or in its VRF, and no end dials the plain
    # listener.
    assert run.strict == [(1, False), (0, True)]
    pin = "" if leader_vrf else "ib_p1r1"
    assert run.binds == [(1, "ib_p1r1", "127.0.0.1"), (0, pin, "127.0.0.1")]
    assert run.plain_dials == []
    # The early screen, then each listener by its port: the plain one refused, the pinned one not.
    assert [(call.args, call.kwargs) for call in egress.call_args_list] == _port_screens(leader_vrf)
    assert run.routes == [
        (
            "info",
            "MPI idle notification TCP route for rank 1: the plain listener's route is a never "
            "path by the port it listens on (storage on ib_p2r1), the pinned listener's route "
            f"through {leader_vrf or 'ib_p1r1'} is not; the pair is served only while it stays "
            "pinned",
        )
    ]


@pytest.mark.parametrize("case", ["unpinned", "pinned", "pinned_only", "vrf"])
def test_a_route_refused_without_a_port_is_judged_by_its_listeners_ports(monkeypatch, case) -> None:
    """A policy rule by destination port refuses every route looked up without a port, and passes
    the routes by the ports the follower's listeners took. The early screen runs before those
    ports exist, so its refusal is only logged: the follower opens its listeners, the leader screens
    each one it would dial by its port, and the group installs TCP. An unpinned pair dials its plain
    listener alone. A pinned pair, whose pinned route without a port is refused too, dials both
    listeners, or for "pinned_only", where the rule also refuses the plain listener's port, its
    pinned listener alone, strict. Where the leader's VRF pins its end, the route is the VRF's, and
    the leader takes NIQL's verdict for the pair as for any other. Fail-before: the refusal without
    a port refused every case before its follower opened a listener (for "vrf", without the
    verdict), and the group kept the existing wait."""
    leader_vrf = "vrf_r1" if case == "vrf" else None
    verdict = {"unpinned": _UNPINNED, "vrf": _LEADER_VRF_PINNED}.get(case, _PINNED)
    refused_ports = (0, 40001) if case == "pinned_only" else (0,)

    def screen(peer, local=None, allow_frontend=False, *, port=0, oif=None):
        return "default-route on front0" if port in refused_ports else None

    egress = Mock(side_effect=screen)
    run = _run_pin_pair(monkeypatch, _pin_choice(**verdict), leader_vrf=leader_vrf, egress=egress)
    assert [transport for transport, _ in run.results] == ["tcp", "tcp"]
    assert run.results[0][1] == (["request"], 1)
    # The early lookups, then each listener the leader dials by its port: the plain one, and the
    # pinned one where the pair pins. A pin by a device has an early lookup of its own, from the
    # card's address through the device.
    screens = _port_screens(leader_vrf)
    if case == "unpinned":
        screens = screens[:2]
    elif case != "vrf":
        screens.insert(1, (("127.0.0.1", "127.0.0.1", False), {"oif": "ib_p1r1"}))
    assert [(call.args, call.kwargs) for call in egress.call_args_list] == screens
    if case == "unpinned":
        assert run.binds == [(1, None, "127.0.0.1"), (0, None, None)]
    else:
        pin = "" if leader_vrf else "ib_p1r1"
        assert run.binds == [(1, "ib_p1r1", "127.0.0.1"), (0, pin, "127.0.0.1")]
    assert run.strict == [(1, False), (0, case == "pinned_only")]
    assert run.plain_dials == []
    routes = [
        "MPI idle notification TCP route for rank 1: the route without a port is a never path "
        "(default-route on front0); the leader screens its listeners by their ports"
    ]
    if case == "pinned_only":
        routes.append(
            "MPI idle notification TCP route for rank 1: the plain listener's route is a never "
            "path by the port it listens on (default-route on front0), the pinned listener's "
            "route through ib_p1r1 is not; the pair is served only while it stays pinned"
        )
    assert run.routes == [("info", route) for route in routes]


@pytest.mark.parametrize(
    "verdict, level",
    [
        (
            dict(
                pin=-1,
                why="strict reverse-path filter",
                end="the destination",
                off_card=True,
                note="not pinned: strict reverse-path filter at the destination (rp_filter 1 on "
                "ib_p1r1, ib_p2r1's route first); the source leaves by ib_p2r1",
            ),
            "info",
        ),
        (
            dict(
                pin=0,
                why="pin off",
                end="the source",
                off_card=True,
                note="unpinned: pin off at the source; the source leaves by ib_p2r1",
            ),
            "info",
        ),
        (
            dict(pin=0, why="pin off", end="the source", note="unpinned: off"),
            "debug",
        ),
    ],
)
def test_a_verdict_that_does_not_pin_opens_plain_channels_and_says_why(
    monkeypatch, verdict, level
) -> None:
    """A gate that declines (INFO), or the pin off at an end (INFO only when an end's TCP leaves by
    another port than its card's): neither end asks NIQL for a device, and the leader connects from
    the source the main routing table picks."""
    choice = _pin_choice(**verdict)
    run = _run_pin_pair(monkeypatch, choice)
    assert [transport for transport, _ in run.results] == ["tcp", "tcp"]
    assert run.binds == [(1, None, "127.0.0.1"), (0, None, None)]
    # Neither end tells NIQL that the pair pins.
    assert run.pinned == [(1, False), (0, False)]
    what = "declined" if verdict["pin"] < 0 else "off"
    words = f"unpinned ({what}: {verdict['why']} at {verdict['end']})"
    assert sorted(run.lines) == sorted(
        [
            (level, f"MPI idle notification TCP pin for rank 1: {words}; {choice.line}"),
            (level, f"MPI idle notification TCP pin at rank 1: {words}; {choice.line}"),
        ]
    )


def test_cards_in_vrfs_are_pinned_by_their_vrfs(monkeypatch) -> None:
    """Rails in per-plane VRFs: both cards' addresses are local only in their VRFs, which pin the
    channels already. The verdict pins with no device to bind, and both ends still tell NIQL the
    pair pins (NIQL_REMOTE_EP_PIN); the leader's channel binds its card's address (NIQL binds it
    in the VRF), and NIQL reports both ends pinned. Fail-before: neither end passed the flag."""
    choice = _pin_choice(pin=1, note="pinned: the source to vrf_r1, the destination to vrf_r1")
    run = _run_pin_pair(monkeypatch, choice, vrf="vrf_r1", pins={0: (1, "ok"), 1: (1, "ok")})
    assert [transport for transport, _ in run.results] == ["tcp", "tcp"]
    assert run.binds == [(1, "", "127.0.0.1"), (0, "", "127.0.0.1")]
    assert run.pinned == [(1, True), (0, True)]
    assert sorted(run.lines) == sorted(
        [
            ("debug", f"MPI idle notification TCP pin for rank 1: pinned; {choice.line}"),
            ("debug", f"MPI idle notification TCP pin at rank 1: pinned; {choice.line}"),
        ]
    )


@pytest.mark.parametrize("case", ["vrf", "pinned", "unpinned"])
def test_each_end_names_the_card_that_holds_its_tcp_address(monkeypatch, case) -> None:
    """Each end's TCP domain names the card whose address it binds, its descriptor's dev:port, so
    NIQL binds in the VRF where that card holds the address. The follower names its card. The
    leader names its card on the follower's rail where it binds that card's address: in a VRF
    ("vrf"), or where the pair pins ("pinned"). Unpinned outside a VRF ("unpinned"), the main
    table picks the leader's source, and its domain names no card. Fail-before: no domain named a
    card, so where two VRFs held the address, NIQL bound by its holders alone."""
    if case == "vrf":
        choice = _pin_choice(pin=1, note="pinned: the source to vrf_r1, the destination to vrf_r1")
        run = _run_pin_pair(monkeypatch, choice, vrf="vrf_r1", pins={0: (1, "ok"), 1: (1, "ok")})
    else:
        run = _run_pin_pair(
            monkeypatch, _pin_choice(**(_PINNED if case == "pinned" else _UNPINNED))
        )
    assert [transport for transport, _ in run.results] == ["tcp", "tcp"]
    leader = None if case == "unpinned" else "127.0.0.1"
    assert run.domains == [
        (1, ("mlx5_0", 1), "127.0.0.1"),
        (0, None if leader is None else ("mlx5_0", 1), leader),
    ]


def test_two_leader_cards_holding_one_address_in_two_vrfs_bind_their_own(monkeypatch) -> None:
    """The leader's cards on two rails hold one address, 127.0.0.1, each in its own plane's VRF,
    and a follower is on each rail. The leader opens a domain for each card, named by it, so NIQL
    binds each dial in its own card's VRF; one domain per address would have bound both in one
    VRF. Fail-before: the leader opened one domain on that address and named no card."""
    choice = _pin_choice(pin=1, note="pinned by the VRFs")
    run = _run_pin_pair(
        monkeypatch,
        choice,
        followers={1: ("mlx5_0", "ib_p1r1", "vrf_r1"), 2: ("mlx5_1", "ib_p1r2", "vrf_r2")},
        rails=[
            ("mlx5_0", "ib_p1r1", "127.0.0.1", "vrf_r1"),
            ("mlx5_1", "ib_p1r2", "127.0.0.1", "vrf_r2"),
        ],
        pins={0: (1, "ok"), 1: (1, "ok"), 2: (1, "ok")},
    )
    assert [transport for transport, _ in run.results] == ["tcp"] * 3
    assert sorted(domain for domain in run.domains if domain[0] == 0) == [
        (0, ("mlx5_0", 1), "127.0.0.1"),
        (0, ("mlx5_1", 1), "127.0.0.1"),
    ]
    assert sorted(domain for domain in run.domains if domain[0] != 0) == [
        (1, ("mlx5_0", 1), "127.0.0.1"),
        (2, ("mlx5_1", 1), "127.0.0.1"),
    ]


def test_a_pair_with_a_vrf_at_one_end_tells_niql_at_both(monkeypatch) -> None:
    """The leader's card is in a VRF and the follower's is not: the verdict pins with no device for
    the source (its VRF pins it) and the follower's card's device for the destination. The leader
    still tells NIQL the pair pins, with no device to bind, so NIQL pins the pair at both ends
    rather than at the follower's alone, and it screens each route as it dials it, from its card's
    address inside the VRF. Fail-before: the leader's end passed neither a device nor the flag."""
    egress = Mock(return_value=None)
    choice = _pin_choice(**_LEADER_VRF_PINNED)
    run = _run_pin_pair(monkeypatch, choice, leader_vrf="vrf_r1", egress=egress)
    assert [transport for transport, _ in run.results] == ["tcp", "tcp"]
    assert run.binds == [(1, "ib_p1r1", "127.0.0.1"), (0, "", "127.0.0.1")]
    assert run.pinned == [(1, True), (0, True)]
    assert sorted(run.lines) == [
        ("debug", f"MPI idle notification TCP pin at rank 1: pinned; {choice.line}"),
        ("debug", f"MPI idle notification TCP pin for rank 1: pinned; {choice.line}"),
    ]
    assert [(call.args, call.kwargs) for call in egress.call_args_list] == _port_screens("vrf_r1")


@pytest.mark.parametrize("refused", [False, True], ids=["vrf_route_passes", "vrf_route_refused"])
def test_a_leader_whose_ipoib_address_only_a_vrf_holds_screens_that_vrfs_route(
    monkeypatch, refused
) -> None:
    """The leader's card is an InfiniBand one whose IPoIB interface sits in vrf_r1: NIQL's
    description of the card's port gives its address and that VRF, while its GID, no IP address,
    names neither. NIQL binds the leader's connection inside vrf_r1, so the leader screens each
    route there, from its card's address, as for a RoCE card in a VRF: it connects where vrf_r1's
    route passes, and not where that route is a never path, though the main table's passes.
    Fail-before: the leader took the VRF from the GID, so it screened the main table's route,
    from no source, and connected over vrf_r1's refused route."""

    def screen(peer, local=None, allow_frontend=False, *, port=0, oif=None):
        return "default-route on front0" if refused and oif == "vrf_r1" else None

    egress = Mock(side_effect=screen)
    choice = _pin_choice(**_LEADER_VRF_PINNED)
    run = _run_pin_pair(monkeypatch, choice, leader_vrf="vrf_r1", egress=egress, ipoib=True)
    # The early screen, then each listener by its port, each inside vrf_r1 from the card's address.
    assert [(call.args, call.kwargs) for call in egress.call_args_list] == _port_screens("vrf_r1")
    if not refused:
        assert [transport for transport, _ in run.results] == ["tcp", "tcp"]
        assert run.binds == [(1, "ib_p1r1", "127.0.0.1"), (0, "", "127.0.0.1")]
        assert run.inactive == []
        return
    assert run.results == [(None, None), (None, None)]
    # The follower opened its listening channel; the leader opened none.
    assert [bind[0] for bind in run.binds] == [1]
    assert run.routes == [
        (
            "info",
            "MPI idle notification TCP route for rank 1: the route without a port is a never path "
            "(default-route on front0); the leader screens its listeners by their ports",
        )
    ]
    line = (
        "MPI idle notification inactive (auto): remote follower 1 has neither RDMA nor a socket "
        "(tcp: the leader's path to it is a never path by the port it listens on "
        "(default-route on front0)); keeping existing wait"
    )
    assert run.inactive == [("info", line)] * 2


def test_a_leader_whose_card_vrf_niql_could_not_read_dials_no_unscreened_route(monkeypatch) -> None:
    """The leader's IPoIB interface sits in vrf_r1. NIQL's first read of its card cannot read
    that VRF; a later one reads it, and the verdict pins the pair by it. vrf_r1's route and the
    main table's are never paths. The leader declines the card's address and dials nothing, and
    the group keeps the existing wait. Fail-before: the leader screened the main table's routes,
    then dialed inside vrf_r1 by a route it never screened."""

    def screen(peer, local=None, allow_frontend=False, *, port=0, oif=None):
        # A lookup from the card's address with no device judges only that address's device.
        return "default-route on front0" if oif == "vrf_r1" or local is None else None

    reads = []

    def leader(local_ip):
        reads.append(local_ip)
        if len(reads) == 1:  # the address kept, its VRF unread: no bind probe
            return _endpoint("host0", "mlx5_0", "ib_p1r1", "127.0.0.1", bind_ok=-1)
        return _endpoint("host0", "mlx5_0", "ib_p1r1", "127.0.0.1", vrf="vrf_r1")

    egress = Mock(side_effect=screen)
    describe = {0: leader, 1: _endpoint("host1", "mlx5_0", "ib_p1r1", "127.0.0.1")}
    choice = _pin_choice(**_LEADER_VRF_PINNED)
    run = _run_pin_pair(monkeypatch, choice, describe=describe, egress=egress, ipoib=True)
    assert reads == [None]
    assert run.binds == []
    # Only ZeroMqQueue's screen of the main table's route.
    assert [(call.args, call.kwargs) for call in egress.call_args_list] == [
        (("127.0.0.1", None, False), {})
    ]
    assert run.results == [(None, None), (None, None)]
    line = (
        "MPI idle notification inactive (auto): remote follower 1 has no socket path for "
        "ZeroMqQueue (the leader's path to it is a never path: default-route on front0); "
        "keeping existing wait"
    )
    assert run.inactive == [("info", line)] * 2


@pytest.mark.skipif(sys.platform != "linux", reason="NIQL binds into a VRF on Linux only")
def test_a_dial_from_a_vrf_card_enters_the_screened_vrf_before_binding_its_address(
    monkeypatch, tmp_path
) -> None:
    """NIQL for real, on a host where only lo, a port of the VRF vrf_r1, holds the cards' address
    127.0.0.1, a plain bind of that address succeeds (as under net.ipv4.ip_nonlocal_bind=1), and
    the main table's route is a never path while vrf_r1's is not. The leader screens its dial
    inside vrf_r1 alone, from its card's address, and NIQL keeps the dial there: the follower's
    listener and the leader's dial each enter vrf_r1 before they bind the address, and the dial
    connects and proves the pair. NIQL reads the host from a tree (its sys_root); its test hooks
    record each bind and stand in for the device bind and for the kernel's answer that vrf_r1 is
    a VRF, since a real VRF needs privileges to create. Fail-before: NIQL bound each address
    plainly first and entered its VRF only when that bind failed, so both sockets bound outside
    vrf_r1, and the dial left by the main table's route, which the screen refuses."""
    import ctypes
    import struct
    from unittest.mock import ANY

    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    lib = _remote_library_or_skip()
    hooks = ctypes.CDLL(os.environ.get(remote_wake._LIBRARY_ENV) or remote_wake._TH_COMMON_LIBRARY)
    if not all(hasattr(hooks, f"niql_test_set_{name}") for name in ("tcp_bind", "bindtodevice")):
        pytest.skip("needs NIQL's test hooks in the helper (a NIQL_TEST_HOOKS=1 build)")
    (tmp_path / "sys/class/net/lo").mkdir(parents=True)
    (tmp_path / "sys/class/net/vrf_r1").mkdir()
    (tmp_path / "sys/class/net/lo/master").symlink_to("../../../devices/virtual/net/vrf_r1")
    (tmp_path / "niql-ifaddrs").write_text("lo 127.0.0.1/8\n")
    (tmp_path / "proc/sys/net/ipv4").mkdir(parents=True)
    (tmp_path / "proc/sys/net/ipv4/ip_nonlocal_bind").write_text("1\n")
    open_domain = lib.domain_open

    def domain_open(options, handle):
        options._obj.sys_root = str(tmp_path).encode()  # NIQL's /sys, /proc and addresses
        return open_domain(options, handle)

    helper = SimpleNamespace(**{**vars(lib), "domain_open": domain_open})
    monkeypatch.setattr(remote_wake, "remote_library", lambda: helper)
    card = _card("mlx5_0", link="roce", vrf="vrf_r1", address="127.0.0.1", netdevs=("lo",))
    monkeypatch.setattr(
        remote_wake, "topology", lambda *args, **kwargs: _topology(card, choice="mlx5_0")
    )

    def describe(*args, **kwargs):
        raise OSError(errno.ENODEV, "no RDMA device")  # no verdict: the pair does not pin

    monkeypatch.setattr(remote_wake, "describe", describe)

    def screen(peer, local=None, allow_frontend=False, *, port=0, oif=None):
        return None if oif == "vrf_r1" else "default-route on front0"

    egress = Mock(side_effect=screen)
    monkeypatch.setattr(remote_wake, "refused_egress", egress)
    binds = {}

    def record(what):
        binds.setdefault(getattr(_RANK, "value", None), []).append(what)
        return 0  # a bind goes on to the real one; a device bind stops here

    def link_kind(request, length, reply, capacity, arg):
        # RTM_GETLINK by IFLA_IFNAME, after the netlink header and struct ifinfomsg; the answer,
        # RTM_NEWLINK, gives vrf_r1 an IFLA_LINKINFO (nested) whose IFLA_INFO_KIND is "vrf".
        data = ctypes.string_at(request, length)
        at, name = 32, b""
        while at + 4 <= length and not name:
            size, kind = struct.unpack_from("=HH", data, at)
            name = data[at + 4 : at + size].rstrip(b"\0") if kind == 3 else b""
            at += max(4, (size + 3) & ~3)
        info = struct.pack("=HHHH", 12, 18 | 0x8000, 8, 1) + b"vrf\0" if name == b"vrf_r1" else b""
        seq = struct.unpack_from("=I", data, 8)[0]
        answer = struct.pack("=IHHII", 32 + len(info), 16, 0, seq, 0) + bytes(16) + info
        ctypes.memmove(reply, answer, len(answer))
        return len(answer)

    # NIQL's hooks: fn(fd, attempt, arg) for each bind (attempt 1 inside a VRF), fn(fd, dev, arg)
    # for SO_BINDTODEVICE, and fn(req, len, reply, cap, arg) for a link query.
    c_int, c_ptr, c_size = ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t
    bind_hook = ctypes.CFUNCTYPE(c_int, c_int, c_int, c_ptr)(
        lambda fd, attempt, arg: record("bind inside the VRF" if attempt else "plain bind")
    )
    device_hook = ctypes.CFUNCTYPE(c_int, c_int, ctypes.c_char_p, c_ptr)(
        lambda fd, device, arg: record(f"SO_BINDTODEVICE {device.decode()}")
    )
    kind_hook = ctypes.CFUNCTYPE(c_int, c_ptr, c_size, c_ptr, c_size, c_ptr)(link_kind)
    # A library that asks the kernel for a master's kind takes vrf_r1's from this stand-in; one that
    # takes any master for a VRF has no such hook.
    set_kinds = getattr(hooks, "niql_test_set_rtnl_link", None)
    world = _ThreadWorld(2)
    tiers = [runtime.WakeTier.REMOTE] * 2
    channels = []

    def run(rank):
        _RANK.value = rank
        worker = IdleNotificationRuntime(
            world.comm(rank),
            "127.0.0.1" if rank else None,
            tiers,
            None,
            remote=("tcp",),
            card=("mlx5_0", "roce", "vrf_r1", 1) if rank else None,
        )
        # The leader's links, (follower, channel, key) each, or the follower's (channel, key).
        state, failed, connected, _ = worker._setup_tcp(rank, [1])
        channel = (state[0][1] if rank == 0 else state[0]) if state else None
        if channel is not None:
            channels.append(channel)
        return failed, connected, channel

    hooks.niql_test_set_tcp_bind(bind_hook, None)
    hooks.niql_test_set_bindtodevice(device_hook, None)
    if set_kinds is not None:
        set_kinds(kind_hook, None)
    try:
        results = _run_ranks(2, run)
        assert [result[:2] for result in results] == [({}, {1}), ({}, {1})]
        entered = ["SO_BINDTODEVICE vrf_r1", "bind inside the VRF"]
        assert binds == {1: entered, 0: entered}, (
            f"each socket must enter vrf_r1 before it binds its address; NIQL's binds by rank: "
            f"{binds}"
        )
        (_, _, dial), (_, _, listener) = results
        for channel in (dial, listener):
            info = channel.info()
            assert (info["tcp_pin"], info["tcp_dev"]) == (1, "vrf_r1"), info
        # The early screen, then the plain listener's by the port it took (NIQL closes the
        # listener once it admits the dial): inside vrf_r1, from the card's address, and never the
        # main table's route, which the screen refuses.
        bound = ("127.0.0.1", "127.0.0.1", False)
        calls = [(call.args, call.kwargs) for call in egress.call_args_list]
        assert calls == [(bound, {"oif": "vrf_r1"}), (bound, {"oif": "vrf_r1", "port": ANY})], calls
        assert calls[1][1]["port"] > 0
    finally:
        for channel in channels:
            channel.close()
        hooks.niql_test_set_tcp_bind(None, None)
        hooks.niql_test_set_bindtodevice(None, None)
        if set_kinds is not None:
            set_kinds(None, None)


def test_each_rail_pair_takes_the_leaders_card_on_that_rail(monkeypatch) -> None:
    """Followers on two rails, two of them on one: the leader describes each of its rail cards
    once, each follower takes its verdict from the leader's descriptor for its own rail (the same
    bytes as the leader's call for that follower), and each of the leader's pinned channels binds
    that rail's device and address."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    def choose(source, destination):
        note = f"pinned: the source to {source.netdev}, the destination to {destination.netdev}"
        return _pin_choice(pin=1, src=source.netdev, dst=destination.netdev, note=note)

    followers = {1: ("mlx5_0", "ib_p1r1"), 2: ("mlx5_3", "ib_p1r3"), 3: ("mlx5_0", "ib_p1r1")}
    rails = [("mlx5_0", "ib_p1r1", "127.0.0.1"), ("mlx5_3", "ib_p1r3", "127.0.0.3")]
    run = _run_pin_pair(monkeypatch, choose, followers=followers, rails=rails)
    assert [transport for transport, _ in run.results] == ["tcp"] * 4
    # Each rail card of the leader's is described once, whatever the number of its followers.
    assert [call for call in run.described if call[0] == 0] == [(0, "mlx5_0"), (0, "mlx5_3")]
    leader = {destination: source for rank, source, destination in run.verdicts if rank == 0}
    followed = [(rank, source, dest) for rank, source, dest in run.verdicts if rank != 0]
    assert sorted(rank for rank, _, _ in followed) == [1, 2, 3] and len(leader) == 3
    for rank, source, destination in followed:
        # The same bytes as the leader's call for this follower, from its card on this rail.
        assert leader[destination] == source
        assert remote_wake.Endpoint.from_bytes(source).device == followers[rank][0]
        assert remote_wake.Endpoint.from_bytes(destination).device == followers[rank][0]
    # The leader's channels, in rank order: each rail's device and address.
    assert [bind for bind in run.binds if bind[0] == 0] == [
        (0, "ib_p1r1", "127.0.0.1"),
        (0, "ib_p1r3", "127.0.0.3"),
        (0, "ib_p1r1", "127.0.0.1"),
    ]
    assert sorted(bind for bind in run.binds if bind[0] != 0) == [
        (1, "ib_p1r1", "127.0.0.1"),
        (2, "ib_p1r3", "127.0.0.1"),
        (3, "ib_p1r1", "127.0.0.1"),
    ]
    assert sorted(text.split(";")[0] for _, text in run.lines) == [
        f"MPI idle notification TCP pin {where} rank {rank}: pinned"
        for where in ("at", "for")
        for rank in (1, 2, 3)
    ]


def test_the_leader_describes_each_port_of_a_device_at_its_own_address(monkeypatch) -> None:
    """The leader's mlx5_0 has an InfiniBand port on one rail and a RoCE port on another, each
    with its own address, and followers on both rails, as _setup_tcp takes them: the leader's
    source on each follower's rail, then its side of the verdict. The leader describes each port
    at its own address, once however many followers it serves, and each pair's verdict takes its
    own port's descriptor. Fail-before: the leader kept one descriptor per device name, so the
    RoCE pair's verdict took the InfiniBand port's, which holds another address, unchecked."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    topology = _topology(
        _card("mlx5_0", port=1, address="127.0.0.1", netdevs=("ib_p1r1",)),
        _card("mlx5_0", port=2, link="roce", address="127.0.0.2", netdevs=("roce_p2r2",)),
    )
    ports = {
        "127.0.0.1": _endpoint("host0", "mlx5_0", "ib_p1r1", "127.0.0.1"),
        "127.0.0.2": _endpoint("host0", "mlx5_0", "roce_p2r2", "127.0.0.2", port=2),
    }
    described = []

    def describe(gpu_pci, device, *, port=None, local_ip=None):
        described.append((device, port, local_ip))
        return ports[local_ip]

    monkeypatch.setattr(remote_wake, "describe", describe)
    monkeypatch.setattr(
        remote_wake,
        "pair_choice",
        lambda source, destination: _pin_choice(src=source.netdev, dst=destination.netdev),
    )
    cache = {}
    sources = []
    for card, netdev in [
        (("mlx5_0", "ib", "", 1), "ib_p1r1"),
        (("mlx5_0", "roce", "", 2), "roce_p2r2"),
        (("mlx5_0", "ib", "", 1), "ib_p1r1"),
    ]:
        local, _, named, refusal = runtime._leader_socket_source(topology, *card)
        assert refusal is None and named == ("mlx5_0", card[3])
        follower = _endpoint("host1", card[0], netdev, "127.0.0.9", port=card[3]).data
        source, choice, note = runtime._leader_choice(topology, None, card, follower, local, cache)
        assert note is None
        sources.append((local, source.address, choice.src_bind))
    assert described == [("mlx5_0", 1, "127.0.0.1"), ("mlx5_0", 2, "127.0.0.2")]
    assert sources == [
        ("127.0.0.1", "127.0.0.1", "ib_p1r1"),
        ("127.0.0.2", "127.0.0.2", "roce_p2r2"),
        ("127.0.0.1", "127.0.0.1", "ib_p1r1"),
    ]


def test_the_leader_looks_up_its_cards_socket_address_once_per_setup(monkeypatch) -> None:
    """Three followers on one InfiniBand card of the leader's, whose socket address NIQL
    describes. The leader looks it up once per setup, by device and port, and the next worker's
    setup looks again. Fail-before: the leader described its card again for each follower."""
    reads = []

    def leader(local_ip):
        reads.append(local_ip)
        return _endpoint("host0", "mlx5_0", "ib_p1r1", "127.0.0.1")

    followers = {rank: ("mlx5_0", "ib_p1r1") for rank in (1, 2, 3)}
    describe = {
        rank: _endpoint(f"host{rank}", "mlx5_0", "ib_p1r1", "127.0.0.1") for rank in followers
    }
    describe[0] = leader
    for _ in range(2):  # two workers
        reads.clear()
        run = _run_pin_pair(
            monkeypatch, _pin_choice(**_PINNED), describe=describe, followers=followers, ipoib=True
        )
        assert [transport for transport, _ in run.results] == ["tcp"] * 4
        # Its socket address (no local_ip) once, then its descriptor for the pairs.
        assert reads == [None, "127.0.0.1"]


def _two_port_roce_host(tmp_path) -> str:
    """A host tree NIQL reads (its ``sys_root``): GPU 0000:03:00.0 and a RoCE card, mlx5_0, behind
    one PCIe switch on NUMA node 0, whose two ports each hold an IPv4 GID on their own network
    device: port 1 10.66.1.11 on eth_p1, port 2 10.66.2.11 on eth_p2. No route, mount or LNet
    network marks either device."""
    root = tmp_path / "two-port-roce"

    def put(path, text):
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)

    def pci(bridges, bdf, vendor, cls):
        function = root / "sys/devices/pci0000:00" / bridges / bdf
        put(function.relative_to(root) / "numa_node", "0\n")
        put(function.relative_to(root) / "vendor", vendor + "\n")
        put(function.relative_to(root) / "class", cls + "\n")
        (root / "sys/bus/pci/devices").mkdir(parents=True, exist_ok=True)
        (root / "sys/bus/pci/devices" / bdf).symlink_to(
            f"../../../devices/pci0000:00/{bridges}/{bdf}"
        )

    def gid(words):
        return ":".join(f"{word:04x}" for word in words) + "\n"

    for cpu in range(8):
        (root / f"sys/devices/system/cpu/cpu{cpu}/node{cpu // 4}").mkdir(parents=True)
    pci("0000:00:01.0/0000:01:00.0/0000:02:00.0", "0000:03:00.0", "0x10de", "0x030200")
    card = "0000:00:01.0/0000:01:00.0/0000:02:01.0"
    pci(card, "0000:04:00.0", "0x15b3", "0x020000")
    device = root / "sys/class/infiniband/mlx5_0"
    device.mkdir(parents=True)
    (device / "device").symlink_to(f"../../../devices/pci0000:00/{card}/0000:04:00.0")
    for port, (ip, netdev) in {1: ("10.66.1.11", "eth_p1"), 2: ("10.66.2.11", "eth_p2")}.items():
        base = f"sys/class/infiniband/mlx5_0/ports/{port}"
        put(f"{base}/state", "4: ACTIVE\n")
        put(f"{base}/link_layer", "Ethernet\n")
        put(f"{base}/rate", "400 Gb/sec (4X)\n")
        a, b, c, d = (int(part) for part in ip.split("."))
        for k in range(4):
            words = (
                (0, 0, 0, 0, 0, 0xFFFF, a << 8 | b, c << 8 | d)
                if k == 3
                else (0xFE80, 0, 0, 0, 0x0200, 0, 0, 0x0300 + port)
            )
            put(f"{base}/gids/{k}", gid(words))
            put(f"{base}/gid_attrs/types/{k}", "RoCE v2\n" if k >= 2 else "IB/RoCE v1\n")
            put(f"{base}/gid_attrs/ndevs/{k}", f"{netdev}\n")
        put(f"sys/class/net/{netdev}/type", "1\n")
    put(
        "proc/net/route",
        "Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT\n",
    )
    put("proc/self/mountinfo", "")
    put("niql-ifaddrs", "eth_p1 10.66.1.11\neth_p2 10.66.2.11\n")
    return str(root)


def test_the_leader_describes_the_port_of_its_card_on_the_followers_rail(
    monkeypatch, tmp_path
) -> None:
    """In NIQL's own reading of a host tree, the leader's card on a follower's rail is port 2 of a
    RoCE card whose two ports each hold an address on their own network device. The leader's
    descriptor for the pair names that port (NIQL's device:port entry): port 2, its address and
    its network device. Fail-before: the lookup named the device alone, NIQL described its first
    port, which holds another address, and the leader had no descriptor for the pair."""
    import functools

    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    _helper_or_skip(_remote_wake.pair_library, "NIQL's pair verdict in the helper")
    # Only the tree's cards count, not a job list of the host running the test: NIQL reads the
    # lists in its environment, and NCCL's configuration files under the tree.
    for name in ("NCCL_IB_HCA", "NCCL_CONF_FILE", "UCX_NET_DEVICES", "NIXL_UCX_NET_DEVICES"):
        monkeypatch.delenv(name, raising=False)
    root = _two_port_roce_host(tmp_path)
    gpu = "0000:03:00.0"
    topology = _remote_wake.topology(gpu, sys_root=root)
    assert [(card.device, card.port, card.address) for card in topology.cards] == [
        ("mlx5_0", 1, "10.66.1.11"),
        ("mlx5_0", 2, "10.66.2.11"),
    ]
    monkeypatch.setattr(
        _remote_wake, "describe", functools.partial(_remote_wake.describe, sys_root=root)
    )
    monkeypatch.setattr(_remote_wake, "pair_choice", lambda source, destination: "verdict")
    follower = _endpoint("host1", "mlx5_0", "eth_p2", "10.66.2.9", port=2).data
    source, choice, note = runtime._leader_choice(
        topology, gpu, ("mlx5_0", "roce", "", 2), follower, "10.66.2.11", {}
    )
    assert (note, choice) == (None, "verdict")
    assert (source.device, source.port, source.address, source.netdev) == (
        "mlx5_0",
        2,
        "10.66.2.11",
        "eth_p2",
    )
    # A follower on port 1 of the same card gets port 1's descriptor.
    own, note = runtime._own_endpoint(gpu, "mlx5_0", 1, "10.66.1.11")
    assert note is None and (own.port, own.address, own.netdev) == (1, "10.66.1.11", "eth_p1")


@pytest.mark.skipif(sys.platform != "linux", reason="NIQL reads a host tree's links on Linux only")
def test_a_roce_card_whose_vrf_niql_could_not_read_has_no_socket_address(
    monkeypatch, tmp_path
) -> None:
    """NIQL for real, on the two-port RoCE host with port 1's network device eth_p1 in the VRF vrf9.
    NIQL takes a RoCE card's VRF from its GID's network device's master link. When that link cannot
    be read (EIO, from NIQL's test hook), NIQL could not read the card. It has no GID then, so it
    gives no socket address and holds none. Neighbours: with no master link, the address is in no
    VRF; with the link read, it is in vrf9. NIQL's hook stands in for the kernel's answer that vrf9
    is a VRF. Fail-before: NIQL read a failed link as no master, so port 1 gave 10.66.1.11 outside
    vrf9, and the caller screened only the main table's route."""
    import ctypes
    import functools
    import struct
    from pathlib import Path

    _helper_or_skip(_remote_wake.pair_library, "NIQL's pair verdict in the helper")
    hooks = ctypes.CDLL(
        os.environ.get(_remote_wake._LIBRARY_ENV) or _remote_wake._TH_COMMON_LIBRARY
    )
    if not all(hasattr(hooks, f"niql_test_set_{name}") for name in ("link_fail", "rtnl_link")):
        pytest.skip("needs NIQL's test hooks in the helper (a NIQL_TEST_HOOKS=1 build)")
    # Only the tree's cards count, not a job list of the host running the test.
    for name in ("NCCL_IB_HCA", "NCCL_CONF_FILE", "UCX_NET_DEVICES", "NIXL_UCX_NET_DEVICES"):
        monkeypatch.delenv(name, raising=False)
    root = _two_port_roce_host(tmp_path)
    (Path(root) / "sys/class/net/vrf9").mkdir()
    master = Path(root) / "sys/class/net/eth_p1/master"
    monkeypatch.setattr(
        _remote_wake, "describe", functools.partial(_remote_wake.describe, sys_root=root)
    )

    def link_kind(request, length, reply, capacity, arg):
        # RTM_GETLINK by IFLA_IFNAME, after the netlink header and struct ifinfomsg; the answer,
        # RTM_NEWLINK, gives vrf9 an IFLA_LINKINFO (nested) whose IFLA_INFO_KIND is "vrf".
        data = ctypes.string_at(request, length)
        at, name = 32, b""
        while at + 4 <= length and not name:
            size, kind = struct.unpack_from("=HH", data, at)
            name = data[at + 4 : at + size].rstrip(b"\0") if kind == 3 else b""
            at += max(4, (size + 3) & ~3)
        info = struct.pack("=HHHH", 12, 18 | 0x8000, 8, 1) + b"vrf\0" if name == b"vrf9" else b""
        seq = struct.unpack_from("=I", data, 8)[0]
        answer = struct.pack("=IHHII", 32 + len(info), 16, 0, seq, 0) + bytes(16) + info
        ctypes.memmove(reply, answer, len(answer))
        return len(answer)

    c_int, c_ptr, c_size = ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t
    kind_hook = ctypes.CFUNCTYPE(c_int, c_ptr, c_size, c_ptr, c_size, c_ptr)(link_kind)

    def port_1():
        topology = _remote_wake.topology("0000:03:00.0", sys_root=root)
        card = next(card for card in topology.cards if card.port == 1)
        return (
            card,
            _remote_wake.card_socket(card),
            _remote_wake.card_holding(topology, "10.66.1.11"),
        )

    hooks.niql_test_set_rtnl_link(kind_hook, None)
    try:
        master.symlink_to("../vrf9")
        hooks.niql_test_set_link_fail(b"net/eth_p1/master", errno.EIO, -1)
        try:
            card, socket, holder = port_1()
        finally:
            hooks.niql_test_set_link_fail(None, 0, 0)
        assert (card.why, card.address, socket, holder) == ("scan", None, (None, ""), None)
        card, socket, holder = port_1()
        assert (socket, holder) == (("10.66.1.11", "vrf9"), (card, "vrf9"))
        master.unlink()
        card, socket, holder = port_1()
        assert (socket, holder) == (("10.66.1.11", ""), (card, ""))
    finally:
        hooks.niql_test_set_rtnl_link(None, None)


def test_an_end_refuses_a_descriptor_of_another_port(monkeypatch) -> None:
    """NIQL describes the port the end names; a descriptor of another port of the device, which
    is a card of its own, is refused, as is one with another address."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    asked = []

    def describe(gpu_pci, device, **kwargs):
        asked.append((device, kwargs))
        return _endpoint("host0", device, "eth_p1", "10.66.2.11", port=1)

    monkeypatch.setattr(_remote_wake, "describe", describe)
    assert runtime._own_endpoint(None, "mlx5_0", 2, "10.66.2.11") == (
        None,
        "its descriptor's card mlx5_0 is port 1, not its card's port 2",
    )
    assert asked == [("mlx5_0", {"port": 2, "local_ip": "10.66.2.11"})]


@pytest.mark.parametrize("who", ["follower", "leader", "address"])
def test_an_end_without_a_matching_descriptor_keeps_the_pair_unpinned(monkeypatch, who) -> None:
    """The follower or the leader cannot describe its card, or NIQL describes the follower's with
    another address than its channel's: there is no verdict, neither end asks for a device, and
    both ends say why at INFO."""
    describe = {
        0: _endpoint("host0", "mlx5_0", "ib_p1r1", "127.0.0.1"),
        1: _endpoint("host1", "mlx5_0", "ib_p1r1", "127.0.0.1"),
    }
    if who == "address":
        describe[1] = _endpoint("host1", "mlx5_0", "ib_p1r1", "192.0.2.7")
        why = "its descriptor's card mlx5_0 holds 192.0.2.7, not its socket address 127.0.0.1"
    else:
        describe[0 if who == "leader" else 1] = OSError(errno.ENOENT, "no pair verdict")
        why = "no descriptor ([Errno 2] no pair verdict)"
    run = _run_pin_pair(monkeypatch, AssertionError("no verdict"), describe=describe)
    assert [transport for transport, _ in run.results] == ["tcp", "tcp"]
    assert run.verdicts == []
    assert run.binds == [(1, None, "127.0.0.1"), (0, None, None)]
    assert run.pinned == [(1, False), (0, False)]
    if who == "leader":
        leader = follower = f"the leader: {why}"
    else:
        leader, follower = f"the follower: {why}", why
    assert sorted(run.lines) == [
        ("info", f"MPI idle notification TCP pin at rank 1: unpinned (no verdict: {follower})"),
        ("info", f"MPI idle notification TCP pin for rank 1: unpinned (no verdict: {leader})"),
    ]


def test_an_end_describes_its_card_with_its_socket_address(monkeypatch) -> None:
    """A RoCE card holds two IPv4 GIDs, and the follower's socket address is the second, which its
    address-map entry chose. NIQL describes the card with the address it is asked for, or else
    with its first GID, so each end asks for its channel's address: the descriptor then matches
    and the pair pins. Fail-before: the follower's descriptor carried the first GID, so the pair
    had no verdict and stayed unpinned."""

    def two_gids(local_ip):
        return _endpoint("host1", "mlx5_0", "ib_p1r1", local_ip or "192.0.2.7")

    describe = {0: _endpoint("host0", "mlx5_0", "ib_p1r1", "127.0.0.1"), 1: two_gids}
    run = _run_pin_pair(monkeypatch, _pin_choice(**_PINNED), describe=describe)
    assert [transport for transport, _ in run.results] == ["tcp", "tcp"]
    assert run.described == [(1, "mlx5_0"), (0, "mlx5_0")]
    assert len(run.verdicts) == 2
    assert run.pinned == [(1, True), (0, True)]


def test_describe_passes_its_address_to_niql(monkeypatch) -> None:
    """``describe`` hands NIQL the address it is given as the options' ``local_ip``, and none when
    it is given none (NIQL's own pick)."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    asked = []

    def endpoint_describe(options, rack_id, out):
        asked.append(options._obj.local_ip)
        return 0

    library = SimpleNamespace(endpoint_describe=endpoint_describe)
    monkeypatch.setattr(remote_wake, "pair_library", lambda: library)
    remote_wake.describe(None, "mlx5_0", local_ip="192.0.2.9")
    remote_wake.describe(None, "mlx5_0")
    assert asked == [b"192.0.2.9", None]


def test_an_endpoint_reads_its_descriptor_and_refuses_a_short_one() -> None:
    import ctypes

    from tensorrt_llm._torch.pyexecutor import remote_wake

    endpoint = _endpoint("host1", "mlx5_11", "ib_p2r4", "172.16.112.64", vrf="")
    assert (endpoint.host, endpoint.device, endpoint.netdev, endpoint.address, endpoint.vrf) == (
        "host1",
        "mlx5_11",
        "ib_p2r4",
        "172.16.112.64",
        "",
    )
    size = ctypes.sizeof(remote_wake._EndpointDesc)
    assert len(endpoint.data) == size
    # A longer descriptor (fields appended) reads as this one.
    longer = bytearray(endpoint.data) + bytes(8)
    longer[:4] = (size + 8).to_bytes(4, sys.byteorder)
    assert remote_wake.Endpoint.from_bytes(bytes(longer)).device == "mlx5_11"
    # A shorter one is refused, as NIQL refuses it.
    with pytest.raises(ValueError, match="too short"):
        remote_wake.Endpoint.from_bytes(endpoint.data[:-1])
    declared = bytearray(endpoint.data)
    declared[:4] = (size - 1).to_bytes(4, sys.byteorder)
    with pytest.raises(ValueError, match="declares"):
        remote_wake.Endpoint.from_bytes(bytes(declared))


# --------------------------------------------------------------------------- the measure
# Where NIQL's verdict says RDMA and TCP are both safe for a pair, the follower gets both channels,
# the leader times them against each other (NIQL's measure), and the follower keeps the faster.


def _run_measured_pair(
    monkeypatch,
    verdict,
    *,
    answer=None,
    measure=True,
    safe=True,
    tcp_refused=None,
    close_fails=None,
):
    """A leader and one remote follower whose pair NIQL finds safe on both transports (``safe``),
    on the fake NIQL, with a 6 ms measure gap. The measure's verdict is scripted: ``verdict`` at the
    leader, ``answer`` at the follower (by default the same). Returns a namespace with the
    transports, the first notice's result, the measure calls, each end's gap and time left to its
    deadline at its call, the channels by transport, the leader's followers line, the pairs' measure
    lines, the leader's cost line, the collectives, and each rank's channels as (tcp, closed) when
    it starts to serve. ``tcp_refused`` refuses TCP domains on those addresses, and
    ``close_fails`` fails a rank's first channel close (the fake's)."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    _fake_zmq_queue(monkeypatch, Mock(side_effect=AssertionError("ZeroMqQueue used")))
    fabric = _FakeNiql(tcp_refused=tcp_refused, close_fails=close_fails)
    _use_fake_niql(monkeypatch, fabric)
    rails = _topology(_card("mlx5_0", address="127.0.0.1", netdevs=("ib0",)), choice="mlx5_0")
    monkeypatch.setattr(remote_wake, "topology", lambda *args, **kwargs: rails)
    monkeypatch.setattr(remote_wake, "refused_egress", Mock(return_value=None))
    monkeypatch.setattr(
        remote_wake,
        "describe",
        lambda gpu_pci, device, **kwargs: _endpoint(
            f"host{_RANK.value}", device, "ib0", "127.0.0.1"
        ),
    )
    choice = _pin_choice(pin=0, why="off", end="the source", note="unpinned", measure=safe)
    monkeypatch.setattr(remote_wake, "pair_choice", lambda source, destination: choice)
    calls = []
    bounds = {}
    entered = {}
    measure_step = runtime.IdleNotificationRuntime._measure_pairs

    def timed_measure_step(self, rank, *args, **kwargs):
        # The clock just before the step reads its own to set its deadline.
        entered[rank] = time.monotonic()
        return measure_step(self, rank, *args, **kwargs)

    def measure_pairs(pairs, gap_ns, deadline):
        calls.append(("time", [(rdma.domain.device, tcp.tcp) for rdma, tcp in pairs]))
        bounds["leader"] = (gap_ns, deadline, time.monotonic())
        return [verdict] * len(pairs)

    def measure_answer(channel, tcp_channel, deadline):
        calls.append(("answer", (channel.tcp, tcp_channel.tcp)))
        bounds["follower"] = (deadline, time.monotonic())
        return verdict if answer is None else answer

    monkeypatch.setattr(runtime.IdleNotificationRuntime, "_measure_pairs", timed_measure_step)
    monkeypatch.setattr(remote_wake, "measure", measure_pairs)
    monkeypatch.setattr(remote_wake, "measure_answer", measure_answer)
    log = _log_levels(monkeypatch)
    world = _ThreadWorld(2)
    tiers = [runtime.WakeTier.REMOTE] * 2
    ends = [None, None]

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(
            comm,
            "127.0.0.1" if rank else None,
            tiers,
            None,
            remote=("rdma", "tcp"),
            card=("mlx5_0", "ib", "", 1) if rank else None,
            measure=measure,
        )
        executor = _remote_executor(rank)
        with worker.worker(executor):
            # This rank's channels as it starts to serve: (tcp, closed) for each.
            with fabric.lock:
                mine = [channel for channel in fabric.channels if channel.rank == rank]
            ends[rank] = sorted((channel.tcp, channel.closed) for channel in mine)
            result = executor.request_broadcaster.idle_notification.count(
                rank,
                [],
                lambda count: comm.bcast(count),
                (lambda: ["request"]) if rank == 0 else None,
            )
        return worker.remote_transport, result

    results = _run_ranks(2, run)
    messages = [(name, str(args[0])) for name, args, _ in log.mock_calls if args]
    cost = "MPI idle notification measure: "
    return SimpleNamespace(
        results=results,
        calls=calls,
        bounds=bounds,
        entered=entered,
        rdma=[channel for channel in fabric.channels if not channel.tcp],
        tcp=[channel for channel in fabric.channels if channel.tcp],
        followers=[text for _, text in messages if text.startswith("MPI idle notification remote")],
        lines=sorted(
            item
            for item in messages
            if item[1].startswith("MPI idle notification measure") and not item[1].startswith(cost)
        ),
        costs=[item for item in messages if item[1].startswith(cost)],
        kinds=world.kinds,
        ends=ends,
    )


_RDMA_SETUP = ["gather", "scatter", "allgather", "allgather"]
_TCP_SETUP = ["gather", "bcast", "gather", "scatter", "allgather", "allgather"]
# The count, and with an RDMA follower the completed loop's meeting before any rank closes.
_RDMA_COUNT = ["bcast", "ibarrier"]


def _assert_measure_cost(run, *, pairs, gap_ms) -> None:
    """Both ends bound the measure alike: NIQL's round trips (``_REMOTE_MEASURE_S``) plus
    ``MEASURE_STEPS`` probe gaps of the leader's ``gap_ms``; the leader times it with that gap and
    logs its cost once, at INFO."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    gap_ns, *leader = run.bounds["leader"]
    assert gap_ns == gap_ms * 1_000_000
    bound = runtime._REMOTE_MEASURE_S + remote_wake.MEASURE_STEPS * gap_ms / 1e3
    # Each end's deadline is the bound past its own clock read in the measure step: between
    # the test's reads on entering the step and in the measure call (1 µs is float rounding).
    for rank, (deadline, called) in ((0, leader), (1, run.bounds["follower"])):
        assert run.entered[rank] + bound - 1e-6 <= deadline <= called + bound + 1e-6
    ((level, text),) = run.costs
    noun = "pair" if pairs == 1 else "pairs"
    assert level == "info"
    assert re.fullmatch(
        rf"MPI idle notification measure: {pairs} {noun} timed in \d+ ms, probes {gap_ms} ms apart",
        text,
    ), text


@pytest.mark.parametrize("choice", ["rdma", "tcp"])
def test_a_pair_safe_on_both_keeps_the_faster_and_closes_the_other(monkeypatch, choice) -> None:
    """The follower gets an RDMA and a TCP channel; the leader times them (one call for its
    pairs) while the follower answers; both ends keep the verdict's channel and close the other,
    and the notice comes on the one kept. The pair's line has both medians and the choice."""
    verdict = _measured(choice=choice, rdma_ns=905_000, tcp_ns=812_000)
    run = _run_measured_pair(monkeypatch, verdict)
    assert [transport for transport, _ in run.results] == [choice, choice]
    assert run.results[0][1] == (["request"], 1)
    assert sorted(run.calls) == [("answer", (False, True)), ("time", [("mlx5_0", True)])]
    # RDMA's setup, TCP's for the measure, the measure's agreement; then the count.
    count = _RDMA_COUNT if choice == "rdma" else ["bcast"]
    assert all(kinds == _RDMA_SETUP + _TCP_SETUP + ["allgather"] + count for kinds in run.kinds)
    # The loser is closed before either end serves, and the one kept is open; all close at the end.
    kept = [(False, False), (True, True)] if choice == "rdma" else [(False, True), (True, False)]
    assert run.ends == [kept, kept]
    assert all(channel.closed for channel in run.rdma + run.tcp)
    words = f"measured rdma 905 µs vs tcp 812 µs, chose {choice}; niql's line"
    assert run.lines == [
        ("debug", f"MPI idle notification measure at rank 1: {words}"),
        ("debug", f"MPI idle notification measure for rank 1: {words}"),
    ]
    _assert_measure_cost(run, pairs=1, gap_ms=6)
    expected = (
        "rdma 1 (the leader sends from mlx5_0 (1)); rank 1: rdma on mlx5_0"
        if choice == "rdma"
        else "tcp 1; rank 1: tcp (measure: tcp faster)"
    )
    assert run.followers == [f"MPI idle notification remote followers: {expected}"]


@pytest.mark.parametrize(
    "which, close_fails",
    [("both", None), ("follower", None), ("both", 0), ("both", 1)],
    ids=["both", "follower", "both-leader_close_fails", "both-follower_close_fails"],
)
def test_a_pair_the_measure_gives_no_verdict_is_set_up_again_on_rdma_alone(
    monkeypatch, which, close_fails
) -> None:
    """No verdict, at both ends or at the follower alone (where the leader had one): neither
    channel's stream is known, so both close at both ends and the pair is set up again on RDMA,
    with no second measure. Where a rank's first close fails, it is logged once, that rank's other
    channel still closes, and every rank sets the pair up again together. Fail-before
    ("close_fails"): the close's OSError left that rank's setup, while the other rank waited in
    the setup's first collective."""
    from tensorrt_llm.logger import logger

    warning = Mock()
    monkeypatch.setattr(logger, "warning", warning)
    failed = _measured(choice=None, why="failed", status=-errno.ETIMEDOUT, rdma_ns=0, tcp_ns=0)
    verdict = failed if which == "both" else _measured(choice="tcp")
    errors = None if close_fails is None else {close_fails: OSError(errno.EIO, "the close failed")}
    run = _run_measured_pair(monkeypatch, verdict, answer=failed, close_fails=errors)
    assert [transport for transport, _ in run.results] == ["rdma", "rdma"]
    assert run.results[0][1] == (["request"], 1)
    expected = _RDMA_SETUP + _TCP_SETUP + ["allgather"] + _RDMA_SETUP + _RDMA_COUNT
    assert all(kinds == expected for kinds in run.kinds)
    assert len(run.rdma) == 4 and len(run.tcp) == 2
    # Both measured channels are closed before either end serves; the new RDMA one is open.
    assert run.ends == [[(False, False), (False, True), (True, True)]] * 2
    assert all(channel.closed for channel in run.rdma + run.tcp)
    why = os.strerror(errno.ETIMEDOUT)
    assert [level for level, text in run.lines if f"no measure verdict ({why})" in text] == [
        "info",
        "info",
    ]
    _assert_measure_cost(run, pairs=1, gap_ms=6)
    closes = [call.args[0] for call in warning.call_args_list if "close" in call.args[0]]
    assert closes == (
        []
        if close_fails is None
        else ["MPI idle notification: a link's close ([Errno 5] the close failed)"]
    )


@pytest.mark.parametrize("case", ["off", "unsafe", "refused"])
def test_without_the_measure_or_a_safe_tcp_path_the_follower_keeps_rdma_alone(
    monkeypatch, case
) -> None:
    """With the measure off (the runtime's static order), no TCP channel
    is set up for an RDMA follower. Where NIQL finds TCP not safe for the pair, or the follower's TCP
    channel cannot open, nothing is measured, and the leader says why at INFO: NIQL's verdict in its
    own words, or the setup's failure."""
    refused = {"127.0.0.1": OSError(errno.EADDRNOTAVAIL, "no such address")}
    run = _run_measured_pair(
        monkeypatch,
        _measured(choice="tcp"),
        measure=case != "off",
        safe=case != "unsafe",
        tcp_refused=refused if case == "refused" else None,
    )
    assert [transport for transport, _ in run.results] == ["rdma", "rdma"]
    assert run.calls == [] and run.tcp == []
    why = {
        "off": None,
        "unsafe": "niql pair host0 -> host1: T7 (rack unknown): tcp 127.0.0.1 (mlx5_0), unpinned",
        "refused": "listen: EADDRNOTAVAIL",
    }[case]
    want = f"MPI idle notification measure for rank 1: not measured ({why}); it keeps rdma alone"
    assert run.lines == ([] if why is None else [("info", want)])
    assert run.costs == [] and run.bounds == {}
    setup = _RDMA_SETUP if case == "off" else _RDMA_SETUP + _TCP_SETUP
    assert all(kinds == setup + _RDMA_COUNT for kinds in run.kinds)


def test_native_measure_times_two_endpoints_and_leaves_both_clean() -> None:
    """NIQL for real, over two TCP pairs on loopback (the first stands in for RDMA, whose probes
    NIQL times the same way): both ends get one verdict with both medians, and afterwards each pair
    carries a sealed notice at once, since nothing of the measure is left on either. The verdict
    is NIQL's rule (``niql_remote_measure_choose``) on the medians it reports, under the names
    the binding gives it."""
    import ctypes

    from tensorrt_llm._torch.pyexecutor import remote_wake

    _remote_library_or_skip()
    first, second = _niql_tcp_pairs(2)
    answer = None
    try:
        deadline = time.monotonic() + 10
        answers = []
        # A daemon, as the pairs' admit threads are: an answer stuck past its join cannot hold the
        # process's exit.
        answer = threading.Thread(
            target=lambda: answers.append(
                remote_wake.measure_answer(first[1], second[1], deadline)
            ),
            daemon=True,
        )
        answer.start()
        # 5 ms probe gaps: the call pauses after every step but its last, so it takes at least
        # MEASURE_STEPS - 1 gaps, where NIQL's 1 ms default would take about a fifth of that.
        start = time.monotonic()
        (verdict,) = remote_wake.measure([(first[0], second[0])], 5_000_000, deadline)
        took = time.monotonic() - start
        answer.join(10)
        assert took >= (remote_wake.MEASURE_STEPS - 1) * 0.005, took
        (answered,) = answers
        assert verdict.status == 0 and verdict.rdma_ns > 0 and verdict.tcp_ns > 0, verdict
        # NIQL's own rule on the two medians, not a copy of it: the first leg (RDMA's) unless the
        # TCP median is lower by more than the tie band.
        choose = remote_wake.bind_native(
            os.environ.get(remote_wake._LIBRARY_ENV) or remote_wake._TH_COMMON_LIBRARY,
            {
                "niql_remote_measure_choose": (
                    ctypes.c_int32,
                    [ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(ctypes.c_int32)],
                    False,
                )
            },
            "niql_remote_",
        ).measure_choose
        why = ctypes.c_int32()
        leg = choose(verdict.rdma_ns, verdict.tcp_ns, ctypes.byref(why))
        # NIQL_REMOTE_MEASURE_EP (1) or _FD (2); NIQL_REMOTE_M_FASTER (1) or _TIE (2).
        assert (verdict.choice, verdict.why) == (
            {1: "rdma", 2: "tcp"}[leg],
            {1: "faster", 2: "tie"}[why.value],
        )
        assert (answered.choice, answered.why, answered.rdma_ns, answered.tcp_ns) == (
            verdict.choice,
            verdict.why,
            verdict.rdma_ns,
            verdict.tcp_ns,
        )
        assert "replies on tcp" in verdict.line
        key = remote_wake.new_key()
        for leader, follower in (first, second):
            leader.send(remote_wake.seal(key, remote_wake.notice_record(3, True, 1)))
            data = follower.receive(time.monotonic() + 5)
            assert remote_wake.open_notice(key, data, 3) == (3, True, 1)
    finally:
        # The answer runs in NIQL on the follower ends until its deadline: close after it.
        if answer is not None and answer.ident is not None:
            answer.join(15)
        if answer is None or not answer.is_alive():
            for leader, follower in (first, second):
                leader.close()
                follower.close()


def _pair_library_or_skip():
    return _helper_or_skip(_remote_wake.pair_library, "NIQL's pair verdict in the helper")


def test_native_pair_verdict_takes_the_gates_at_both_ends() -> None:
    """NIQL's own verdict over descriptors as this binding lays them out: a pure function of the two
    descriptors, so both ends agree; each gate's reason names its end."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    _pair_library_or_skip()
    crossed = dict(route_first=0, route_dev="ib_p2r1")
    src = _endpoint("host0", "mlx5_0", "ib_p1r1", "172.16.64.61", **crossed)
    dst = _endpoint("host1", "mlx5_0", "ib_p1r1", "172.16.64.63", **crossed)
    pinned = remote_wake.pair_choice(src, dst)
    assert pinned == remote_wake.pair_choice(src, dst)
    assert (pinned.pin, pinned.why, pinned.src_bind, pinned.dst_bind) == (
        1,
        "ok",
        "ib_p1r1",
        "ib_p1r1",
    )
    # RDMA and TCP are both safe on these cards, so the auto request asks for the measure; the
    # line keeps TCP's pin with TCP, the next transport.
    assert pinned.measure is True
    assert pinned.note == "pinned: the source to ib_p1r1, the destination to ib_p1r1"
    assert (
        "rdma and tcp both safe: measure; then tcp (pinned: the source to ib_p1r1, the destination to "
        "ib_p1r1)" in pinned.line
    )
    # The measure's probe gap comes from the destination's deepest idle state: twice its target
    # residency, at least 1 ms (also when it is unknown, as here); the source's does not count.
    assert pinned.measure_gap_ns == 1_000_000
    deep = _endpoint("host1", "mlx5_0", "ib_p1r1", "172.16.64.63", idle_us=3000, **crossed)
    assert remote_wake.pair_choice(src, deep).measure_gap_ns == 6_000_000
    assert remote_wake.pair_choice(deep, dst).measure_gap_ns == 1_000_000
    # A card without an IPv4 address carries no TCP: RDMA alone, nothing to measure, no pin.
    rdma_only = remote_wake.pair_choice(src, _endpoint("host1", "mlx5_0", "ib_p1r1", ""))
    assert (rdma_only.measure, rdma_only.pin, rdma_only.measure_gap_ns) == (False, 0, 0)
    assert "excluded: tcp (destination: no IPv4 address on the card)" in rdma_only.line
    # Strict rp_filter with another port's route first, at the destination.
    strict = _endpoint("host1", "mlx5_0", "ib_p1r1", "172.16.64.63", rp_filter=1, **crossed)
    declined = remote_wake.pair_choice(src, strict)
    assert (declined.pin, declined.why, declined.end, declined.off_card) == (
        -1,
        "strict reverse-path filter",
        "the destination",
        True,
    )
    assert declined.src_bind == declined.dst_bind == ""
    assert declined.note == (
        "not pinned: strict reverse-path filter at the destination (rp_filter 1 on ib_p1r1, "
        "ib_p2r1's route first); the source leaves by ib_p2r1"
    )
    # Off at an end, and two cards in different subnets.
    off = _endpoint("host0", "mlx5_0", "ib_p1r1", "172.16.64.61", wanted=False, **crossed)
    unasked = remote_wake.pair_choice(off, dst)
    assert (unasked.pin, unasked.why, unasked.end) == (0, "pin off", "the source")
    far = _endpoint("host1", "mlx5_11", "ib_p2r4", "172.16.112.64")
    apart = remote_wake.pair_choice(src, far)
    assert (apart.pin, apart.why, apart.end) == (-1, "not one subnet", "both ends")
    # Cards in VRFs: pinned by their VRFs, with no device to bind.
    vrf_src = _endpoint("host0", "roce_vf0_r1", "roce_vf0_r1", "240.0.0.144", vrf="vrf_r1_n0")
    vrf_dst = _endpoint("host1", "roce_vf0_r1", "roce_vf0_r1", "240.0.0.145", vrf="vrf_r1_n0")
    in_vrfs = remote_wake.pair_choice(vrf_src, vrf_dst)
    assert (in_vrfs.pin, in_vrfs.src_bind, in_vrfs.dst_bind) == (1, "", "")
    assert in_vrfs.note == "pinned: the source to vrf_r1_n0, the destination to vrf_r1_n0"


@pytest.mark.parametrize(
    "plain_follower, strict",
    [(False, False), (True, False), (True, True)],
    ids=["pinned", "plain", "strict"],
)
def test_native_pin_binds_both_ends_of_a_loopback_pair_to_the_device(
    plain_follower, strict
) -> None:
    """NIQL's TCP pin for real: a TCP channel pair whose ends both bind lo connects pinned, each end
    reports lo as its device, and a sealed notice goes through. A leader that binds lo while the
    follower offers only its plain listener connects to that listener: the leader's pin falls back
    (-1), the follower asked none (0), and the notice still goes through. A strict leader facing
    that follower dials nothing: its connect is refused (``ECONNREFUSED``), as the runtime's
    strict pairs need, whose plain route a screen refused."""
    import socket

    from tensorrt_llm._torch.pyexecutor import remote_wake

    _remote_library_or_skip()
    if not sys.platform.startswith("linux"):
        pytest.skip("SO_BINDTODEVICE is Linux's")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, b"lo")
        except PermissionError as error:
            pytest.skip(f"this kernel refuses an unprivileged SO_BINDTODEVICE: {error}")
    if strict:
        with pytest.raises(OSError) as refused:
            _niql_tcp_pairs(1, bind_device="lo", plain_follower=True, strict=True)
        assert refused.value.errno == errno.ECONNREFUSED
        return
    ((leader, follower),) = _niql_tcp_pairs(1, bind_device="lo", plain_follower=plain_follower)
    try:
        infos = [end.info() for end in (leader, follower)]
        if plain_follower:
            assert [(info["transport"], info["tcp_pin"]) for info in infos] == [
                ("tcp", -1),
                ("tcp", 0),
            ]
        else:
            for info in infos:
                assert (info["transport"], info["tcp_pin"], info["tcp_dev"]) == ("tcp", 1, "lo")
        key = remote_wake.new_key()
        leader.send(remote_wake.seal(key, remote_wake.notice_record(0, True, 1)))
        data = follower.receive(time.monotonic() + 5)
        assert remote_wake.open_notice(key, data, 0) == (0, True, 1)
    finally:
        leader.close()
        follower.close()

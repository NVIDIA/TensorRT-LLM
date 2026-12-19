# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for a remote follower's socket: its address (the card verdict, the address map, the front
end) and NIQL's never rules for its path."""

import errno
import json
import os
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Callable, cast
from unittest.mock import Mock

import pytest

# _socket_paths_allowed and _own_retained_lists are autouse fixtures: importing them applies them here.
from _torch.pyexecutor.idle_notification_test_utils import (  # noqa: F401
    _RANK,
    _WAKE_DEFAULTS,
    _card,
    _described,
    _endpoint,
    _fake_mpi_world,
    _fake_zmq_queue,
    _FakeNiql,
    _helper_or_skip,
    _log_levels,
    _own_retained_lists,
    _remote_executor,
    _remote_library_or_skip,
    _run_ranks,
    _SendLib,
    _socket_paths_allowed,
    _ThreadWorld,
    _topology,
    _use_fake_niql,
)

from tensorrt_llm._torch.pyexecutor import remote_wake as _remote_wake
from tensorrt_llm._torch.pyexecutor.idle_notification_runtime import IdleNotificationRuntime

pytestmark = pytest.mark.cpu_only

# The never rules' screens, as remote_wake defines them; the section "Socket paths" tests them on host shapes.
_REFUSED_PATH = _remote_wake.refused_path
_REFUSED_EGRESS = _remote_wake.refused_egress


# ---------------------------------------------------------------------------
# Socket addresses: a remote follower's TCP address comes from the card verdict that gives it its
# RDMA card, each rank its own GPU's card; the address map is an override, and the front end is used
# only by the operator's opt-in. The hosts are fakes of NIQL's topology, with no helper or sysfs.

_GPU_NODE0 = "0000:01:00.0"
_GPU_NODE1 = "0000:81:00.0"


# A front end whose RDMA function carries the default route (and reaches the file servers).
_FRONT_END = dict(link="roce", fabric=False, tier=0, why="default-route", address="198.51.100.5")


def _fabric(shape: str):
    """A two-socket host's topology per GPU, its interfaces' IPv4 addresses and VRF-held addresses.

    - "ib": InfiniBand rails with IPoIB interfaces: mlx5_0 and mlx5_1 on node 0 (both fabric cards
      there; the rule chooses mlx5_0), mlx5_11 on node 1, and the front end mlx5_3.
    - "ib-vrf": as "ib", with each rail's IPoIB interface in a VRF of its own, which holds its
      address; the cards' GIDs, which are no IP addresses, name no VRF.
    - "roce-vrf": RoCE rail functions in per-plane VRFs, whose addresses only their VRFs hold:
      roce_vf0_r1 on node 0, roce_vf0_r3 on node 1, and the front end.
    - "plain-roce": a RoCE port with no fabric evidence, and the front end: no card.
    - "front-end-only": only the front end is up.
    """
    front = _card("mlx5_3", netdevs=("front0",), **_FRONT_END)
    interfaces = {"front0": "198.51.100.5"}
    vrfs = {}
    if shape in ("ib", "ib-vrf"):
        interfaces.update(ibp3s0="172.16.1.5", ibp4s0="172.16.2.5", ibp131s0="172.16.12.5")
        if shape == "ib-vrf":
            vrfs = {
                "172.16.1.5": "vrf_ib_r1",
                "172.16.2.5": "vrf_ib_r2",
                "172.16.12.5": "vrf_ib_r12",
            }

        def cards(node):
            here, there = ((2, "ok"), (0, "other-socket"))[:: 1 if node == 0 else -1]
            return (
                _card("mlx5_0", tier=here[0], why=here[1], netdevs=("ibp3s0",)),
                _card("mlx5_1", tier=here[0], why=here[1], netdevs=("ibp4s0",)),
                _card("mlx5_11", tier=there[0], why=there[1], numa=1, netdevs=("ibp131s0",)),
                front,
            )

        topologies = {
            _GPU_NODE0: _topology(*cards(0), choice="mlx5_0"),
            _GPU_NODE1: _topology(*cards(1), choice="mlx5_11"),
        }
    elif shape == "roce-vrf":
        interfaces.update(eth_vf0_r1="10.40.1.2", eth_vf0_r3="10.40.3.2")
        vrfs = {"10.40.1.2": "vrf_r1", "10.40.3.2": "vrf_r3"}

        def cards(node):
            here, there = ((2, "ok"), (0, "other-socket"))[:: 1 if node == 0 else -1]

            def rail(device, address, vrf, numa, tier):
                netdev = device.replace("roce_", "eth_")
                return _card(
                    device,
                    link="roce",
                    vrf=vrf,
                    address=address,
                    numa=numa,
                    tier=tier[0],
                    why=tier[1],
                    netdevs=(netdev,),
                )

            return (
                rail("roce_vf0_r1", "10.40.1.2", "vrf_r1", 0, here),
                rail("roce_vf0_r3", "10.40.3.2", "vrf_r3", 1, there),
                front,
            )

        topologies = {
            _GPU_NODE0: _topology(*cards(0), choice="roce_vf0_r1"),
            _GPU_NODE1: _topology(*cards(1), choice="roce_vf0_r3"),
        }
    elif shape == "plain-roce":
        interfaces.update(eth2="10.10.0.5")
        plain = _card(
            "mlx5_0",
            link="roce",
            fabric=False,
            tier=0,
            why="not-fabric",
            address="10.10.0.5",
            netdevs=("eth2",),
        )
        topologies = {
            gpu: _topology(plain, front, why="not-fabric") for gpu in (_GPU_NODE0, _GPU_NODE1)
        }
    else:
        topologies = {
            gpu: _topology(front, why="default-route") for gpu in (_GPU_NODE0, _GPU_NODE1)
        }
    return topologies, interfaces, vrfs


def _on_host(monkeypatch, shape: str, gpu: str = _GPU_NODE0) -> None:
    """Pin the follower's host to a :func:`_fabric` shape, as ``gpu``.

    Its GPU, NIQL's topology per GPU (recorded as ``remote_wake.topology_calls``) and its
    interfaces' IPv4 addresses. Choosing an address opens no socket: any that does fails the test.
    """
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    topologies, interfaces, vrfs = _fabric(shape)
    calls = []

    def topology(gpu_pci=None, **options):
        calls.append((gpu_pci, options))
        return topologies[gpu_pci]

    monkeypatch.setattr(runtime.remote_wake, "gpu_pci_address", Mock(return_value=gpu))
    monkeypatch.setattr(runtime.remote_wake, "topology", topology)
    monkeypatch.setattr(runtime.remote_wake, "topology_calls", calls, raising=False)
    # NIQL describes each card's port with the address of the card's one interface, and the VRF
    # that holds that address.
    _described(
        monkeypatch,
        {
            (card.device, card.port): next(
                (interfaces[name] for name in card.netdevs if name in interfaces), ""
            )
            for found in topologies.values()
            for card in found.cards
        },
        vrfs,
    )
    monkeypatch.setattr(runtime.socket, "socket", Mock(side_effect=AssertionError("a socket")))
    monkeypatch.setattr(runtime.socket, "gethostname", Mock(return_value="worker.example"))


def _follower_world(monkeypatch, remote="auto", frontend="0"):
    """A two-rank world in which this process is remote follower 1; the leader runs on "leader"."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    wakes = [
        (frontend, "leader"),
        (*_WAKE_DEFAULTS, "worker"),
    ]
    executor, comm, _ = _fake_mpi_world(
        monkeypatch,
        1,
        [["auto", "auto"], [remote, remote], wakes],
        lambda failure: [(None, False), failure],
    )
    tiers = [runtime.WakeTier.REMOTE] * 2
    monkeypatch.setattr(runtime, "_select_wake_tiers", Mock(return_value=(tiers, None)))
    return executor, comm


def _address_lines(log) -> list:
    """Rank 1's socket-address lines, as ``(level, line)``."""
    return [
        (name, args[0])
        for name, args, _ in log.mock_calls
        if name in ("info", "debug")
        and str(args[0]).startswith("MPI idle notification: rank 1's socket address is ")
    ]


def test_a_cards_socket_address_is_its_roce_gids_or_niqls_for_its_port(monkeypatch) -> None:
    """A RoCE card's sockets use the address of the GID its endpoint uses. Any other card's use the
    address NIQL describes the card's port with: an InfiniBand card's IPoIB interface, that port's
    own. A function with two ports lists both ports' interfaces for each, and their names need not
    follow the ports: here ib1 is port 1's and ib0 port 2's. Fail-before (every card described as
    its function's port 1, as the lookup by name was blind to the port): port 2 took port 1's."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    asked = _described(monkeypatch, {("mlx5_0", 1): "172.16.2.5", ("mlx5_0", 2): "172.16.1.5"})
    # RoCE: the address of the GID its endpoint uses; NIQL is not asked.
    roce = _card("mlx5_4", link="roce", address="10.40.1.2", netdevs=("eth4",))
    assert remote_wake.card_address(roce) == "10.40.1.2"
    assert asked == []
    # InfiniBand: its GID is no IP address, so the address NIQL describes its port with.
    port1 = _card("mlx5_0", netdevs=("ib0", "ib1"))
    port2 = _card("mlx5_0", port=2, address="fe80::2", netdevs=("ib0", "ib1"))
    assert remote_wake.card_address(port1) == "172.16.2.5"
    assert remote_wake.card_address(port2) == "172.16.1.5"
    assert asked == [("mlx5_0", 1), ("mlx5_0", 2)]
    # NIQL describes the port with no address; a RoCE card with only IPv6 GIDs likewise.
    assert remote_wake.card_address(_card("mlx5_1", netdevs=("ib1",))) is None
    assert remote_wake.card_address(_card("mlx5_5", link="roce", address="fd00::5")) is None


def test_the_card_holding_an_address_is_found_by_gid_or_niqls_description(monkeypatch) -> None:
    """An address-map entry names the card that holds it: a RoCE card by its GID, any other by the
    address NIQL describes its port with. Port 2 holds its own address and not port 1's, although
    both ports' interfaces are in its list. Fail-before (every card described as port 1): port 2
    held port 1's address and not its own."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    _described(monkeypatch, {("mlx5_0", 1): "172.16.2.5", ("mlx5_0", 2): "172.16.1.5"})
    port2 = _card("mlx5_0", port=2, netdevs=("ib0", "ib1"))
    roce = _card("mlx5_4", link="roce", address="10.40.1.2", netdevs=("eth4",))
    found = _topology(port2, roce)
    assert remote_wake.card_holding(found, "10.40.1.2") == (roce, "")
    assert remote_wake.card_holding(found, "172.16.1.5") == (port2, "")
    # Port 1's address: port 2 does not hold it, and port 1 is not in this view.
    assert remote_wake.card_holding(found, "172.16.2.5") is None
    assert remote_wake.card_holding(found, "203.0.113.9") is None


def test_a_port_description_that_cannot_be_read_leaves_no_socket_address(monkeypatch) -> None:
    """NIQL's description of a card's port can fail: a helper without the pair verdict, or EMFILE
    or ENFILE while NIQL reads the host. That card then has no socket address and holds none, and
    the setup goes on to the group's vote; an OSError that left card_address or card_holding would
    fail that rank's startup while the others waited in the vote."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    def no_description(*args, **kwargs):
        raise OSError(errno.EMFILE, os.strerror(errno.EMFILE))

    monkeypatch.setattr(remote_wake, "describe", no_description)
    ib = _card("mlx5_0", netdevs=("ib0",))
    assert remote_wake.card_address(ib) is None
    assert remote_wake.card_holding(_topology(ib), "172.16.1.5") is None


def test_a_cards_socket_address_comes_with_the_vrf_that_holds_it(monkeypatch) -> None:
    """The VRF that holds a card's socket address comes from the lookup that gives the address: a
    RoCE card's from its GID, and any other card's from NIQL's description of its port, the VRF of
    its network device (an InfiniBand card's IPoIB interface), which its GID, no IP address, does
    not name. An address outside a VRF has none, and a card with no address none either. The card
    that holds an address comes with that VRF too. Fail-before: the address came alone, and the
    callers took the VRF from the GID, which on InfiniBand names none."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    _described(
        monkeypatch,
        {("mlx5_0", 1): "172.16.1.5", ("mlx5_1", 1): "172.16.2.5"},
        {"172.16.1.5": "vrf_ib_r1"},
    )
    roce = _card("roce_vf0_r1", link="roce", vrf="vrf_r1", address="10.40.1.2")
    assert remote_wake.card_socket(roce) == ("10.40.1.2", "vrf_r1")
    ib0, ib1 = _card("mlx5_0", netdevs=("ib0",)), _card("mlx5_1", netdevs=("ib1",))
    assert remote_wake.card_socket(ib0) == ("172.16.1.5", "vrf_ib_r1")
    assert remote_wake.card_socket(ib1) == ("172.16.2.5", "")
    assert remote_wake.card_socket(_card("mlx5_2", netdevs=("ib2",))) == (None, "")
    found = _topology(ib1, ib0, roce)
    assert remote_wake.card_holding(found, "172.16.1.5") == (ib0, "vrf_ib_r1")
    assert remote_wake.card_holding(found, "10.40.1.2") == (roce, "vrf_r1")


def test_a_card_whose_vrf_niql_could_not_read_has_no_socket_address(monkeypatch) -> None:
    """NIQL keeps an address whose VRF it could not read, with no VRF, and skips its bind probe
    (bind_ok -1). That VRF is unknown, not none, so the card gives and holds no socket address;
    a reread gives the address in its VRF. A VRF read as none keeps the address, also where the
    kernel refused the bind probe. Fail-before: the unread VRF read as none."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    unread = set()

    def describe(gpu_pci, device, *, port=None, local_ip=None, **kwargs):
        if device == "mlx5_1":  # no VRF, its bind probe refused (as without privilege)
            return _endpoint("host", device, "ib1", "172.16.2.5", port=port, bind_ok=0)
        if device in unread:  # this read keeps the address, but not its VRF
            unread.discard(device)
            return _endpoint("host", device, "ib0", "172.16.1.5", port=port, bind_ok=-1)
        return _endpoint("host", device, "ib0", "172.16.1.5", port=port, vrf="vrf_ib_r1")

    monkeypatch.setattr(remote_wake, "describe", describe)
    ib0, ib1 = _card("mlx5_0", netdevs=("ib0",)), _card("mlx5_1", netdevs=("ib1",))
    unread.add("mlx5_0")
    assert remote_wake.card_socket(ib0) == (None, "")
    assert remote_wake.card_socket(ib0) == ("172.16.1.5", "vrf_ib_r1")
    unread.add("mlx5_0")
    assert remote_wake.card_holding(_topology(ib1, ib0), "172.16.1.5") is None
    assert remote_wake.card_holding(_topology(ib1, ib0), "172.16.1.5") == (ib0, "vrf_ib_r1")
    assert remote_wake.card_socket(ib1) == ("172.16.2.5", "")


def test_each_port_of_a_two_port_function_has_its_own_socket_address(monkeypatch) -> None:
    """One InfiniBand function with two ports lists both ports' IPoIB interfaces for each: ib1 is
    port 1's and ib0 port 2's. The rank's card is port 1, so its socket address is ib1's, as NIQL
    describes port 1. A map entry with ib0's address names port 2, which the rule does not admit
    for the rank: refused, and port 1's address serves. Fail-before (every card described as port
    1): port 2 had no address of its own, so the entry was on no card."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    executor, comm = _follower_world(monkeypatch)
    _on_host(monkeypatch, "ib")
    port1 = _card("mlx5_0", tier=2, netdevs=("ib0", "ib1"))
    port2 = _card("mlx5_0", port=2, tier=0, why="not-fabric", netdevs=("ib0", "ib1"))
    monkeypatch.setattr(
        runtime.remote_wake,
        "topology",
        Mock(return_value=_topology(port1, port2, choice="mlx5_0")),
    )
    _described(monkeypatch, {("mlx5_0", 1): "172.16.2.5", ("mlx5_0", 2): "172.16.1.5"})
    monkeypatch.setenv("TLLM_MPI_IDLE_NOTIFICATION_ADDRESSES", json.dumps({"worker": "172.16.1.5"}))
    log = _log_levels(monkeypatch)
    result = runtime.prepare_idle_notification(executor)
    assert isinstance(result, IdleNotificationRuntime)
    assert (result._address, result._card[0]) == ("172.16.2.5", "mlx5_0")
    assert _address_lines(log) == [
        (
            "info",
            "MPI idle notification: rank 1's socket address is 172.16.2.5, from its card mlx5_0 "
            "(tier 2); its address-map entry 172.16.1.5 is refused (on mlx5_0, not this rank's "
            "card: not-fabric)",
        )
    ]


@pytest.mark.parametrize("failing", [False, True], ids=["read", "second_gpu_unreadable"])
def test_the_probe_prints_each_gpus_view_or_only_why_it_cannot(monkeypatch, failing) -> None:
    """``remote_wake --probe`` reads the host's cards, then each GPU's view of them, and prints a
    line per GPU, then one JSON line with every card and each GPU's choice, why and card tiers. A
    read that fails, the second GPU's too, prints only its diagnostic and returns 1: no GPU's
    line and no JSON line. Fail-before ("second_gpu_unreadable"): the error escaped the probe
    with a traceback, after the first GPU's line."""
    import io
    from contextlib import redirect_stderr, redirect_stdout

    from tensorrt_llm._torch.pyexecutor import remote_wake

    gpus = [_GPU_NODE0, _GPU_NODE1]
    near, far = dict(tier=1), dict(tier=0, why="other-socket")
    views = {
        None: _topology(_card("mlx5_0"), _card("mlx5_1", numa=1)),
        _GPU_NODE0: replace(
            _topology(_card("mlx5_0", **near), _card("mlx5_1", numa=1, **far), choice="mlx5_0"),
            line="mlx5_0 (tier 1)",
        ),
        _GPU_NODE1: replace(
            _topology(_card("mlx5_0", **far), _card("mlx5_1", numa=1, **near), choice="mlx5_1"),
            numa=1,
            line="mlx5_1 (tier 1)",
        ),
    }
    read = []

    def topology(gpu_pci=None, **options):
        read.append(gpu_pci)
        if failing and gpu_pci == _GPU_NODE1:
            raise OSError(errno.EIO, "Input/output error")
        return views[gpu_pci]

    monkeypatch.setattr(remote_wake, "topology", topology)
    monkeypatch.setattr(remote_wake, "_topology_gpus", lambda sys_root: list(gpus))
    monkeypatch.setattr(remote_wake.socket, "gethostname", lambda: "host0.example")
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        status = remote_wake.probe(["--probe"])

    assert read == [None, *gpus]
    if failing:
        assert (status, out.getvalue()) == (1, "")
        assert err.getvalue() == "remote_wake --probe: [Errno 5] Input/output error\n"
        return
    assert (status, err.getvalue()) == (0, "")
    *lines, last = out.getvalue().splitlines()
    assert lines == [
        f"host0 GPU {_GPU_NODE0}: mlx5_0 (tier 1)",
        f"host0 GPU {_GPU_NODE1}: mlx5_1 (tier 1)",
    ]
    assert last.startswith("JSON ")
    found = json.loads(last[len("JSON ") :])
    assert found["host"] == "host0"
    assert [card["device"] for card in found["cards"]] == ["mlx5_0", "mlx5_1"]
    assert found["gpus"] == [
        {
            "gpu": _GPU_NODE0,
            "numa": 0,
            "choice": "mlx5_0",
            "why": "ok",
            "tiers": {"mlx5_0:1": 1, "mlx5_1:1": "other-socket"},
        },
        {
            "gpu": _GPU_NODE1,
            "numa": 1,
            "choice": "mlx5_1",
            "why": "ok",
            "tiers": {"mlx5_0:1": "other-socket", "mlx5_1:1": 1},
        },
    ]


@pytest.mark.parametrize("shape", ["ib", "ib-vrf", "roce-vrf"])
def test_two_ranks_on_one_host_take_their_own_cards_addresses(monkeypatch, shape) -> None:
    """With no address map, each rank's socket address is its own GPU's card's: ranks whose GPUs
    sit on the two sockets of one host get their own cards' addresses, as for RDMA. The VRF that
    holds the address comes with it: its RoCE GID's, or ("ib-vrf") its IPoIB interface's, which
    NIQL's description of the card's port gives, since an InfiniBand GID names none. Fail-before
    ("ib-vrf"): the VRF came from the GID, so a follower whose address only a VRF holds counted as
    one that ZeroMqQueue could carry."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    expected = {
        "ib": [
            (_GPU_NODE0, ("mlx5_0", "ib", "", 1), "172.16.1.5", None),
            (_GPU_NODE1, ("mlx5_11", "ib", "", 1), "172.16.12.5", None),
        ],
        # Its card's VRF is its GID's, none: the rail the leader matches its own card to.
        "ib-vrf": [
            (_GPU_NODE0, ("mlx5_0", "ib", "", 1), "172.16.1.5", "vrf_ib_r1"),
            (_GPU_NODE1, ("mlx5_11", "ib", "", 1), "172.16.12.5", "vrf_ib_r12"),
        ],
        "roce-vrf": [
            (_GPU_NODE0, ("roce_vf0_r1", "roce", "vrf_r1", 1), "10.40.1.2", "vrf_r1"),
            (_GPU_NODE1, ("roce_vf0_r3", "roce", "vrf_r3", 1), "10.40.3.2", "vrf_r3"),
        ],
    }[shape]
    for gpu, card, address, vrf in expected:
        executor, comm = _follower_world(monkeypatch)
        _on_host(monkeypatch, shape, gpu)
        log = _log_levels(monkeypatch)
        result = runtime.prepare_idle_notification(executor)
        assert isinstance(result, IdleNotificationRuntime)
        assert (result._address, result._card, result._gpu_pci) == (address, card, gpu)
        assert cast(Any, runtime.remote_wake).topology_calls == [
            (gpu, {"local_ip": None, "devices": None})
        ]
        # Its own card, and nothing fell back: DEBUG.
        assert _address_lines(log) == [
            (
                "debug",
                f"MPI idle notification: rank 1's socket address is {address}, from its card "
                f"{card[0]} (tier 2)" + (f"; its card is in VRF {vrf}" if vrf else ""),
            )
        ]
        # ZeroMqQueue binds by the main table, so it cannot carry a follower whose address only a
        # VRF holds; every rank learns that from the follower's answer.
        assert comm.allgather.call_args_list[-1].args[0] == (None, bool(vrf))
        assert result._addressless == ({1} if vrf else set())


@pytest.mark.parametrize(
    "entry, address, source, refused",
    [
        # On the rank's own card: the operator's choice.
        ("172.16.1.5", "172.16.1.5", "its address-map entry, on its card mlx5_0 (tier 2)", None),
        # On another fabric card on the GPU's socket, which the rule admits but did not choose.
        ("172.16.2.5", "172.16.2.5", "its address-map entry, on its card mlx5_1 (tier 2)", None),
        # On the other socket's card, as a per-host map gives a rank on node 1: refused.
        (
            "172.16.12.5",
            "172.16.1.5",
            "its card mlx5_0 (tier 2)",
            "its address-map entry 172.16.12.5 is refused (on mlx5_11, not this rank's card: "
            "other-socket)",
        ),
        # The front end, also when an RDMA function holds it: refused.
        (
            "198.51.100.5",
            "172.16.1.5",
            "its card mlx5_0 (tier 2)",
            "its address-map entry 198.51.100.5 is refused (on mlx5_3, not this rank's card: "
            "default-route)",
        ),
        # ibp3s0's second address (after 172.16.1.5, which the interfaces' read gives): a card's
        # IPoIB address is its interface's first, the one NIQL describes the card with. Refused.
        (
            "172.16.1.6",
            "172.16.1.5",
            "its card mlx5_0 (tier 2)",
            "its address-map entry 172.16.1.6 is refused (not a card's GID or its IPoIB "
            "interface's first address)",
        ),
        # On no card at all, loopback included: refused.
        (
            "203.0.113.9",
            "172.16.1.5",
            "its card mlx5_0 (tier 2)",
            "its address-map entry 203.0.113.9 is refused (not a card's GID or its IPoIB "
            "interface's first address)",
        ),
        (
            "127.0.0.1",
            "172.16.1.5",
            "its card mlx5_0 (tier 2)",
            "its address-map entry 127.0.0.1 is refused (not a card's GID or its IPoIB "
            "interface's first address)",
        ),
        # Not an address: refused, and the card's address serves.
        (
            3221225994,
            "172.16.1.5",
            "its card mlx5_0 (tier 2)",
            "its address-map entry is unusable (The address map's entry is not a string)",
        ),
    ],
)
def test_an_address_map_entry_wins_only_on_a_card_the_rule_admits_for_the_rank(
    monkeypatch, entry, address, source, refused
) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    executor, comm = _follower_world(monkeypatch)
    _on_host(monkeypatch, "ib")
    monkeypatch.setenv("TLLM_MPI_IDLE_NOTIFICATION_ADDRESSES", json.dumps({"worker": entry}))
    log = _log_levels(monkeypatch)
    result = runtime.prepare_idle_notification(executor)
    assert isinstance(result, IdleNotificationRuntime)
    assert result._address == address
    # NIQL's GID preference follows a well-formed entry.
    options = cast(Any, runtime.remote_wake).topology_calls[0][1]
    assert options["local_ip"] == (entry if isinstance(entry, str) else None)
    # A refused entry is a fallback, logged at INFO with its reason; an honoured one at DEBUG.
    assert _address_lines(log) == [
        (
            "info" if refused else "debug",
            f"MPI idle notification: rank 1's socket address is {address}, from {source}"
            + (f"; {refused}" if refused else ""),
        )
    ]


def test_a_malformed_address_map_is_refused_and_the_cards_address_serves(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    executor, comm = _follower_world(monkeypatch)
    _on_host(monkeypatch, "ib")
    monkeypatch.setenv("TLLM_MPI_IDLE_NOTIFICATION_ADDRESSES", "not JSON")
    log = _log_levels(monkeypatch)
    result = runtime.prepare_idle_notification(executor)
    assert result._address == "172.16.1.5"
    [(level, line)] = _address_lines(log)
    assert level == "info"
    assert line.startswith(
        "MPI idle notification: rank 1's socket address is 172.16.1.5, from its card mlx5_0 "
        "(tier 2); its address-map entry is unusable ("
    )


@pytest.mark.parametrize("gpu, card", [(_GPU_NODE0, "roce_vf0_r1"), (_GPU_NODE1, "roce_vf0_r3")])
def test_a_per_host_rail_map_is_an_override_only_on_its_own_socket(monkeypatch, gpu, card) -> None:
    """A map whose host entry is the card of the host's first GPU (one address per host, as a
    bench's rail map gives): a rank on that socket keeps it, a rank on the other socket refuses it
    and takes its own card's address, so no rank's socket crosses sockets."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    executor, comm = _follower_world(monkeypatch)
    _on_host(monkeypatch, "roce-vrf", gpu)
    monkeypatch.setenv("TLLM_MPI_IDLE_NOTIFICATION_ADDRESSES", '{"worker": "10.40.1.2"}')
    log = _log_levels(monkeypatch)
    result = runtime.prepare_idle_notification(executor)
    vrf = card.replace("roce_vf0_", "vrf_")
    address = {"roce_vf0_r1": "10.40.1.2", "roce_vf0_r3": "10.40.3.2"}[card]
    assert (result._address, result._card) == (address, (card, "roce", vrf, 1))
    bound = f"; its card is in VRF {vrf}"
    assert _address_lines(log) == [
        (
            "debug",
            "MPI idle notification: rank 1's socket address is 10.40.1.2, from its address-map "
            f"entry, on its card roce_vf0_r1 (tier 2){bound}",
        )
        if card == "roce_vf0_r1"
        else (
            "info",
            "MPI idle notification: rank 1's socket address is 10.40.3.2, from its card "
            f"roce_vf0_r3 (tier 2){bound}; its address-map entry 10.40.1.2 is refused (on "
            "roce_vf0_r1, not this rank's card: other-socket)",
        )
    ]


@pytest.mark.parametrize(
    "shape, why", [("plain-roce", "not-fabric"), ("front-end-only", "default-route")]
)
@pytest.mark.parametrize("remote", ["auto", "tcp"])
def test_no_card_means_no_socket_address_and_never_the_front_end(
    monkeypatch, shape, why, remote
) -> None:
    """No fabric card for the GPU: no RDMA, and no socket address either. The follower does not
    look for a route to the leader's host, so the group keeps the existing wait."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    executor, comm = _follower_world(monkeypatch, remote)
    _on_host(monkeypatch, shape)
    monkeypatch.setattr(
        runtime.socket, "gethostbyname", Mock(side_effect=AssertionError("resolved"))
    )
    monkeypatch.setattr(runtime, "_route_source", Mock(side_effect=AssertionError("routed")))
    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    assert runtime.prepare_idle_notification(executor) is None
    note = (
        f"no fabric card for its GPU ({why}); "
        "TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP=1 allows the front end"
    )
    assert comm.allgather.call_args_list[-1].args[0] == (note, False)
    assert info.call_args_list[-1].args[0] == (
        f"MPI idle notification inactive (auto): rank 1: {note}; keeping existing wait"
    )
    comm.Dup.assert_not_called()


@pytest.mark.parametrize("case", ["no_card", "card", "lnet"])
def test_the_front_end_opt_in_routes_only_a_follower_without_a_card(monkeypatch, case) -> None:
    """With TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP=1 (the leader's value), a follower without a
    card takes the address its host routes to the leader's host from; a follower with a card keeps
    its card's; and a front end that LNet's networks name stays refused."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    executor, comm = _follower_world(monkeypatch, frontend="1")
    _on_host(monkeypatch, "ib" if case == "card" else "plain-roce")
    resolve = Mock(return_value="198.51.100.1")
    monkeypatch.setattr(runtime.socket, "gethostbyname", resolve)
    monkeypatch.setattr(runtime, "_route_source", Mock(return_value="198.51.100.7"))
    screens = []

    def refused_path(address, allow_frontend=False, sys_root=None):
        screens.append((address, allow_frontend))
        return "lnet on front0.160" if case == "lnet" and address == "198.51.100.7" else None

    monkeypatch.setattr(runtime.remote_wake, "refused_path", refused_path)
    log = _log_levels(monkeypatch)
    result = runtime.prepare_idle_notification(executor)
    route = "its route to the leader's host leader (198.51.100.1)"
    if case == "card":
        assert (result._address, result._card) == ("172.16.1.5", ("mlx5_0", "ib", "", 1))
        resolve.assert_not_called()
        assert screens == [("172.16.1.5", False)]
        # Its card, even with the opt-in set: nothing fell back, so DEBUG.
        assert [level for level, _ in _address_lines(log)] == ["debug"]
    elif case == "no_card":
        assert (result._address, result._card, result._allow_frontend) == (
            "198.51.100.7",
            None,
            True,
        )
        resolve.assert_called_once_with("leader")
        runtime._route_source.assert_called_once_with("198.51.100.1")
        assert screens == [("198.51.100.7", True)]
        # The front end instead of a card: off its tier, so INFO with the reason.
        assert _address_lines(log) == [
            (
                "info",
                f"MPI idle notification: rank 1's socket address is 198.51.100.7, from {route}, "
                "under TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP=1; no fabric card for its GPU "
                "(not-fabric)",
            )
        ]
    else:
        assert result is None
        assert comm.allgather.call_args_list[-1].args[0] == (
            f"no fabric card for its GPU (not-fabric); {route} leaves from 198.51.100.7, which is "
            "on a never path: lnet on front0.160",
            False,
        )


def test_a_follower_whose_card_has_no_ipv4_address_keeps_rdma_alone(monkeypatch) -> None:
    """An InfiniBand card without an IPoIB address gives no socket address; the follower keeps
    notification on RDMA, and ZeroMqQueue cannot carry it."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    executor, comm = _follower_world(monkeypatch)
    _on_host(monkeypatch, "ib")
    _described(monkeypatch, {})
    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    result = runtime.prepare_idle_notification(executor)
    note = (
        "its card mlx5_0 has no IPv4 address; "
        "TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP=1 allows the front end"
    )
    assert (result._address, result._address_note, result._card) == (None, note, None)
    assert result._addressless == {1}
    assert (
        f"MPI idle notification: rank 1 has no socket address ({note}); it needs RDMA on its "
        "fabric card" in [call.args[0] for call in info.call_args_list]
    )


def _rail_cards():
    """The leader's host: a card on each of two rails, each in its plane's VRF."""
    return _topology(
        _card("roce_vf0_r1", link="roce", vrf="vrf_r1", address="10.40.1.1", tier=2),
        _card(
            "roce_vf0_r3",
            link="roce",
            vrf="vrf_r3",
            address="10.40.3.1",
            numa=1,
            tier=0,
            why="other-socket",
        ),
        choice="roce_vf0_r1",
    )


@pytest.mark.parametrize("leader_bind", ["vrf", "plain"])
def test_the_leader_connects_to_each_tcp_follower_from_its_own_card_on_its_rail(
    monkeypatch, leader_bind
) -> None:
    """Followers 1 and 2 listen on cards of two rails. The leader connects to each from its own
    card on that rail: bound to that card's address when only its VRF holds it (NIQL binds it in
    the VRF), else from the source the main routing table picks, which the screen judges."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    _fake_zmq_queue(monkeypatch, Mock(side_effect=AssertionError("ZeroMqQueue used")))
    fabric = _FakeNiql()
    _use_fake_niql(monkeypatch, fabric)
    rails = _rail_cards()
    if leader_bind == "plain":
        rails = _topology(
            *(replace(card, vrf="") for card in rails.cards), choice=rails.choice.device
        )
    monkeypatch.setattr(remote_wake, "topology", lambda *args, **kwargs: rails)
    egress = Mock(return_value=None)
    monkeypatch.setattr(remote_wake, "refused_egress", egress)
    world = _ThreadWorld(3)
    tiers = [runtime.WakeTier.REMOTE] * 3
    vrf = leader_bind == "vrf"
    cards = {
        1: ("roce_vf0_r1", "roce", "vrf_r1" if vrf else "", 1),
        2: ("roce_vf0_r3", "roce", "vrf_r3" if vrf else "", 1),
    }

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(
            comm, "127.0.0.1" if rank else None, tiers, None, remote=("tcp",), card=cards.get(rank)
        )
        executor = _remote_executor(rank)
        with worker.worker(executor):
            result = executor.request_broadcaster.idle_notification.count(
                rank,
                [],
                lambda count: comm.bcast(count),
                (lambda: ["request"]) if rank == 0 else None,
            )
        return worker.remote_transport, result

    results = _run_ranks(3, run)
    assert [transport for transport, _ in results] == ["tcp"] * 3
    assert results[0][1] == (["request"], 1)
    leader = [domain.address for domain in fabric.tcp_domains if domain.rank == 0]
    if vrf:
        assert leader == ["10.40.1.1", "10.40.3.1"]
        sources = ["10.40.1.1", "10.40.3.1"]
        # A source bound inside its VRF takes the VRF's route, which the screen asks through it.
        routes = [{"oif": "vrf_r1"}, {"oif": "vrf_r3"}]
    else:
        # One domain for both: the main table's source.
        assert leader == [None]
        sources = [None, None]
        routes = [{}, {}]
    # Each follower's route is screened before its listener exists, then with the port it took.
    assert [(call.args, call.kwargs) for call in egress.call_args_list] == [
        (("127.0.0.1", source, False), route) for source, route in zip(sources, routes)
    ] + [
        (("127.0.0.1", source, False), {**route, "port": 40000 + rank})
        for rank, source, route in zip((1, 2), sources, routes)
    ]


def test_a_leader_without_a_card_on_a_followers_rail_never_dials_it(monkeypatch) -> None:
    """Follower 2's card is on a rail and VRF the leader has no card on: the leader never dials it
    from another card. Its address is local only in its VRF, so ZeroMqQueue cannot carry it either,
    and the group keeps the existing wait."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake
    from tensorrt_llm.logger import logger

    _fake_zmq_queue(monkeypatch, Mock(side_effect=AssertionError("ZeroMqQueue used")))
    fabric = _FakeNiql()
    _use_fake_niql(monkeypatch, fabric)
    monkeypatch.setattr(remote_wake, "topology", lambda *args, **kwargs: _rail_cards())
    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    world = _ThreadWorld(3)
    tiers = [runtime.WakeTier.REMOTE] * 3
    cards = {1: ("roce_vf0_r1", "roce", "vrf_r1", 1), 2: ("roce_vf1_r9", "roce", "vrf_p9", 1)}

    def run(rank):
        _RANK.value = rank
        worker = IdleNotificationRuntime(
            world.comm(rank),
            "127.0.0.1" if rank else None,
            tiers,
            None,
            remote=("tcp",),
            addressless=(2,),
            card=cards.get(rank),
        )
        executor = _remote_executor(rank)
        executor._idle_notification_runtime = worker
        with worker.worker(executor):
            seen = executor.request_broadcaster.idle_notification
        return seen, worker.remote_transport

    assert _run_ranks(3, run) == [(None, None)] * 3
    # The leader opened one channel, to follower 1, from its card on that rail.
    assert [domain.address for domain in fabric.tcp_domains if domain.rank == 0] == ["10.40.1.1"]
    inactive = [call.args[0] for call in info.call_args_list if "inactive" in call.args[0]]
    assert (
        inactive
        == [
            "MPI idle notification inactive (auto): remote follower 2 has neither RDMA nor a socket "
            "(tcp: the leader has no fabric card on its rail (roce_vf1_r9, roce, vrf vrf_p9)); "
            "keeping existing wait"
        ]
        * 3
    )


# ---------------------------------------------------------------------------
# Socket paths: NIQL's never rules (niql_remote_path_rules) for a socket follower's address and the
# leader's connection, on host shapes NIQL reads from a fake tree.

# Host shapes: main-table routes (netdev, destination, mask, gateway), mounts, LNet's networks and each
# netdev's IPv4 address.
# - "ib-rails": InfiniBand rails, each with an IPoIB device (ib0); an Ethernet front end (front0) that
#   carries the default route and reaches the NFS server; a storage port (stor1) for Lustre, which LNet's
#   networks name together with the front end's VLAN front0.160.
# - "roce-vrf": RoCE rails whose virtual functions sit in per-plane VRFs (rail1v0), the front end and the
#   storage port.
# - "front-end-only": one front end, which also reaches the NFS and CIFS servers.
# - "storage-nic": a file server on its own network, behind a device without the default route.
_HOSTS = {
    "ib-rails": SimpleNamespace(
        routes=[
            ("front0", "0.0.0.0", "0.0.0.0", "198.51.100.1"),
            ("front0", "198.51.100.0", "255.255.255.0", None),
            ("front0.160", "10.20.2.0", "255.255.255.0", None),
            ("stor1", "10.30.3.0", "255.255.255.0", None),
            ("stor1", "10.30.0.0", "255.255.254.0", "10.30.3.1"),
            ("ib0", "172.16.1.0", "255.255.255.0", None),
        ],
        mounts=[
            "30 1 0:77 / /lustre rw - lustre 10.30.0.100@o2ib:/fs0 rw,flock",
            "31 1 0:78 / /home rw - nfs4 files:/home rw,vers=4.1,addr=203.0.113.72,"
            "clientaddr=198.51.100.5",
        ],
        lnet="o2ib(stor1,front0.160)",
        addresses={
            "front0": "198.51.100.5",
            "front0.160": "10.20.2.5",
            "stor1": "10.30.3.5",
            "ib0": "172.16.1.5",
        },
    ),
    "roce-vrf": SimpleNamespace(
        routes=[
            ("front0", "0.0.0.0", "0.0.0.0", "198.51.100.1"),
            ("front0", "198.51.100.0", "255.255.255.0", None),
            ("stor1", "10.30.3.0", "255.255.255.0", None),
            ("stor1", "10.30.0.0", "255.255.254.0", "10.30.3.1"),
        ],
        mounts=[
            "30 1 0:77 / /lustre rw - lustre 10.30.0.120@o2ib:/fs0 rw",
            "31 1 0:78 / /home rw - nfs4 files:/home rw,addr=203.0.113.80",
        ],
        lnet="o2ib(stor1)",
        addresses={"front0": "198.51.100.41", "stor1": "10.30.3.41", "rail1v0": "10.40.3.222"},
    ),
    "front-end-only": SimpleNamespace(
        routes=[
            ("front0", "0.0.0.0", "0.0.0.0", "198.51.100.1"),
            ("front0", "198.51.100.0", "255.255.255.0", None),
        ],
        mounts=[
            "31 1 0:78 / /home rw - nfs4 nfs:/home rw,addr=203.0.113.20,clientaddr=198.51.100.103",
            "32 1 0:79 / /data rw - cifs //files/data rw,addr=203.0.113.5",
        ],
        lnet=None,
        addresses={"front0": "198.51.100.103"},
    ),
    # A file server on its own network, behind a device without the default route.
    "storage-nic": SimpleNamespace(
        routes=[
            ("eth0", "0.0.0.0", "0.0.0.0", "10.0.0.1"),
            ("eth0", "10.0.0.0", "255.255.255.0", None),
            ("stor0", "192.168.50.0", "255.255.255.0", None),
        ],
        mounts=["31 1 0:78 / /data rw - nfs4 nas:/data rw,addr=192.168.50.10"],
        lnet=None,
        addresses={"eth0": "10.0.0.5", "stor0": "192.168.50.5"},
    ),
}


def _host(tmp_path, shape: str):
    """The shape's /proc and /sys files under tmp_path; returns (sys_root, its interfaces' addresses).

    NIQL reads the interfaces' addresses from the tree's niql-ifaddrs file.
    """
    import socket
    import struct

    def word(ip: str) -> str:
        return f"{struct.unpack('=I', socket.inet_aton(ip))[0]:08X}"

    host = _HOSTS[shape]
    root = tmp_path / shape
    lines = ["Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT"]
    for netdev, dest, mask, gateway in host.routes:
        flags = 0x3 if gateway else 0x1  # RTF_UP, plus RTF_GATEWAY
        lines.append(
            f"{netdev}\t{word(dest)}\t{word(gateway or '0.0.0.0')}\t{flags:04X}\t0\t0\t0\t"
            f"{word(mask)}\t0\t0\t0"
        )
    (root / "proc/net").mkdir(parents=True)
    (root / "proc/net/route").write_text("\n".join(lines) + "\n")
    (root / "proc/self").mkdir(parents=True)
    (root / "proc/self/mountinfo").write_text("".join(line + "\n" for line in host.mounts))
    if host.lnet:
        (root / "sys/module/lnet/parameters").mkdir(parents=True)
        (root / "sys/module/lnet/parameters/networks").write_text(host.lnet + "\n")
    (root / "niql-ifaddrs").write_text(
        "".join(f"{netdev} {ip}\n" for netdev, ip in host.addresses.items())
    )
    return str(root), host.addresses


@pytest.fixture
def niql_path_rules():
    """NIQL's path rules, in the helper (libth_common.so or TLLM_REMOTE_WAKE_LIBRARY)."""
    _helper_or_skip(_remote_wake.remote_library, "NIQL's path rules in the helper")


_RULES = {
    ("ib-rails", "front0"): ("default-route", "storage"),
    ("ib-rails", "front0.160"): ("lnet",),
    ("ib-rails", "stor1"): ("storage", "lnet"),
    ("ib-rails", "ib0"): (),
    ("roce-vrf", "front0"): ("default-route", "storage"),
    ("roce-vrf", "stor1"): ("storage", "lnet"),
    ("roce-vrf", "rail1v0"): (),
    ("front-end-only", "front0"): ("default-route", "storage"),
    ("storage-nic", "eth0"): ("default-route",),
    ("storage-nic", "stor0"): ("storage",),
}


@pytest.mark.parametrize("shape, netdev", sorted(_RULES))
def test_never_rules_name_the_front_end_storage_and_lnet(
    niql_path_rules, tmp_path, shape, netdev
) -> None:
    root, addresses = _host(tmp_path, shape)
    assert _remote_wake.path_rules(addresses[netdev], root) == (netdev, _RULES[(shape, netdev)])


def test_an_ipv6_default_route_is_a_default_route(niql_path_rules, tmp_path) -> None:
    root, addresses = _host(tmp_path, "storage-nic")
    with open(os.path.join(root, "niql-ifaddrs"), "a") as handle:
        handle.write("lo 127.0.0.1\n")
    zeros = "0" * 32
    with open(os.path.join(root, "proc/net/ipv6_route"), "w") as handle:
        # stor0's IPv6 default route; lo's reject route, which never counts.
        handle.write(
            f"{zeros} 00 {zeros} 00 fe80{'0' * 27}1 00000400 00000001 00000000 00000003  stor0\n"
        )
        handle.write(
            f"{zeros} 00 {zeros} 00 {zeros} ffffffff 00000001 00000000 00200200       lo\n"
        )
    assert _remote_wake.path_rules(addresses["stor0"], root) == (
        "stor0",
        ("default-route", "storage"),
    )
    assert _remote_wake.path_rules("127.0.0.1", root) == ("lo", ())


@pytest.mark.parametrize(
    "shape, netdev, frontend, refused",
    [
        ("ib-rails", "front0", False, "default-route, storage on front0"),
        ("ib-rails", "front0", True, None),
        ("ib-rails", "front0.160", True, "lnet on front0.160"),
        ("ib-rails", "stor1", True, "storage, lnet on stor1"),
        ("ib-rails", "ib0", False, None),
        ("roce-vrf", "front0", False, "default-route, storage on front0"),
        ("roce-vrf", "rail1v0", False, None),
        ("front-end-only", "front0", False, "default-route, storage on front0"),
        ("front-end-only", "front0", True, None),
        ("storage-nic", "stor0", True, "storage on stor0"),
    ],
)
def test_socket_addresses_keep_off_never_paths_unless_the_front_end_is_allowed(
    niql_path_rules, tmp_path, shape, netdev, frontend, refused
) -> None:
    root, addresses = _host(tmp_path, shape)
    assert _REFUSED_PATH(addresses[netdev], frontend, root) == refused


@pytest.mark.parametrize(
    "flags, rules, refused, frontend_refused",
    [
        (0x0, (), None, None),
        (0x10, ("default-route",), "default-route on dev0", None),
        # A storage check that could not run: never admitted, even as the front end.
        (0x10000, ("unchecked",), "unchecked on dev0", "unchecked on dev0"),
        (
            0x10010,
            ("default-route", "unchecked"),
            "default-route, unchecked on dev0",
            "default-route, unchecked on dev0",
        ),
    ],
)
def test_a_path_whose_storage_check_could_not_run_is_refused(
    monkeypatch, flags, rules, refused, frontend_refused
) -> None:
    def path_rules(root, address, netdev, size, out):
        netdev.value = b"dev0"
        out._obj.value = flags
        return 0

    helper = SimpleNamespace(path_rules=path_rules)
    monkeypatch.setattr(_remote_wake, "remote_library", lambda: helper)
    assert _remote_wake.path_rules("10.9.0.5") == ("dev0", rules)
    assert _REFUSED_PATH("10.9.0.5") == refused
    assert _REFUSED_PATH("10.9.0.5", allow_frontend=True) == frontend_refused


def test_paths_a_storage_scan_could_not_hold_are_refused(niql_path_rules, tmp_path) -> None:
    """NIQL's scan holds 256 file system servers; with one more, a path it did not find on its
    way to a server is unchecked, never clean, and no socket uses it."""
    root, addresses = _host(tmp_path, "ib-rails")
    with open(os.path.join(root, "proc/self/mountinfo"), "a") as handle:
        for i in range(257):
            handle.write(
                f"{40 + i} 1 0:{100 + i} / /m{i} rw - nfs4 s{i}:/x rw,"
                f"addr=10.50.{i // 200}.{i % 200 + 1}\n"
            )
    assert _remote_wake.path_rules(addresses["ib0"], root) == ("ib0", ("unchecked",))
    assert _REFUSED_PATH(addresses["ib0"], True, root) == "unchecked on ib0"
    # The servers' path itself was found: the front end, which the switch still admits.
    assert _REFUSED_PATH(addresses["front0"], True, root) is None


def test_an_address_no_device_holds_or_routes_is_refused(niql_path_rules, tmp_path) -> None:
    root = tmp_path / "empty"
    root.mkdir()
    (root / "niql-ifaddrs").write_text("")
    assert _REFUSED_PATH("192.0.2.9", True, str(root)) == "no network device holds or routes it"


def test_the_leaders_connection_leaves_from_the_kernels_source_or_its_vrf(
    niql_path_rules, tmp_path
) -> None:
    def source(netdev):
        # The kernel's route: its source address, and the device it leaves through, here the one
        # that holds that address.
        return lambda peer, **route: (addresses[netdev], netdev)

    root, addresses = _host(tmp_path, "ib-rails")
    # The kernel's source towards a peer on the IPoIB rail is ib0's; towards one only the default
    # route reaches, the front end's.
    assert _REFUSED_EGRESS("172.16.1.9", None, False, root, source("ib0")) is None
    assert _REFUSED_EGRESS("10.70.0.5", None, False, root, source("front0")) == (
        "default-route, storage on front0"
    )
    assert _REFUSED_EGRESS("10.70.0.5", None, True, root, source("front0")) is None
    # A connection bound inside its VRF leaves from its rail VF's address, whatever the kernel
    # would pick for an unbound one.
    root, addresses = _host(tmp_path, "roce-vrf")
    front_end = source("front0")
    assert _REFUSED_EGRESS("10.40.4.1", "10.40.3.222", False, root, front_end) is None
    assert _REFUSED_EGRESS("10.40.4.1", None, False, root, front_end) == (
        "default-route, storage on front0"
    )

    # Its VRF's table routes it, through any device of the VRF, and so does a rule that selects by
    # its source: the screen asks for that route through the VRF device, from the bound address,
    # and judges the device it leaves through by NIQL's rules too.
    def vrf_route(netdev, from_bound=None):
        def route(peer, *, port=0, oif=None, src=None):
            assert oif == "plane1"
            if from_bound is not None and src == "10.40.3.222":
                return addresses["rail1v0"], from_bound  # a rule for the bound source
            return addresses["rail1v0"], netdev

        return route

    bound = ("10.40.4.1", "10.40.3.222", False, root)
    assert _REFUSED_EGRESS(*bound, vrf_route("rail1v0"), oif="plane1") is None
    assert _REFUSED_EGRESS(*bound, vrf_route("stor1"), oif="plane1") == "storage, lnet on stor1"
    # A rule for the bound source, ahead of the VRF's own, sends the connection out the storage
    # port, though the VRF's table alone would take the rail. Fail-before: the route was asked
    # without the source, so the screen judged the rail.
    assert _REFUSED_EGRESS(*bound, vrf_route("rail1v0", from_bound="stor1"), oif="plane1") == (
        "storage, lnet on stor1"
    )


def test_the_kernels_source_for_a_connection(niql_path_rules) -> None:
    assert _remote_wake.egress_address("127.0.0.1") == ("127.0.0.1", "lo")
    # The same lookup asked with a bound source (the helper's niql_remote_egress_route_from).
    assert _remote_wake.egress_address("127.0.0.1", src="127.0.0.1") == ("127.0.0.1", "lo")


class _EgressLib:
    """NIQL's TCP route query (``niql_remote_egress_route``): records each query, and answers
    ``result``, the source address and the device the route leaves through. The same query with
    a bound source (``niql_remote_egress_route_from``) is recorded with that source. Its earlier
    form, ``niql_remote_egress_tcp``, answers the source alone."""

    # NIQL's card rules (niql_remote_path_rules, niql_remote_netdev_rules), which a case sets.
    path_rules: Callable[..., int]
    netdev_rules: Callable[..., int]

    def __init__(
        self, result: int = 0, source: bytes = b"10.0.0.7", device: bytes = b"rail0"
    ) -> None:
        self.result, self.source, self.device = result, source, device
        self.queries: list = []

    def egress_route(self, peer, port, oif, out):
        self.queries.append((peer, port, oif))
        if self.result >= 0:
            out._obj.src, out._obj.dev = self.source, self.device
        return self.result

    def egress_route_from(self, peer, port, oif, src, out):
        self.queries.append((peer, port, oif, src))
        if self.result >= 0:
            out._obj.src, out._obj.dev = self.source, self.device
        return self.result

    def egress_tcp(self, peer, port, oif, src, cap):
        self.queries.append((peer, port, oif))
        if self.result >= 0:
            src.value = self.source
        return self.result


def test_the_route_query_asks_for_tcp_with_the_port_and_device(monkeypatch) -> None:
    """The source and the device the route leaves through come from NIQL's TCP route query, with
    the destination port and the device to leave through when the caller has them (0 and none
    otherwise), and the route screen passes them on. Fail-before: the screen asked by address
    alone, with a connected UDP socket."""
    lib = _EgressLib()
    monkeypatch.setattr(_remote_wake, "remote_library", lambda: lib)
    route = ("10.0.0.7", "rail0")
    assert _remote_wake.egress_address("10.0.0.9", port=4791, oif="rail0") == route
    assert _remote_wake.egress_address("10.0.0.9") == route
    assert lib.queries == [(b"10.0.0.9", 4791, b"rail0"), (b"10.0.0.9", 0, None)]
    monkeypatch.setattr(_remote_wake, "path_rules", Mock(return_value=("rail0", ())))
    assert _REFUSED_EGRESS("10.0.0.9", port=4791, oif="rail0") is None
    assert lib.queries[-1] == (b"10.0.0.9", 4791, b"rail0")
    _remote_wake.path_rules.assert_called_once_with("10.0.0.7", None)


def test_a_bound_connections_route_query_carries_its_source(monkeypatch) -> None:
    """A socket bound inside its VRF is routed from the address it binds, so a policy rule that
    selects by source applies to it: the screen asks NIQL's TCP route query with that source
    (``niql_remote_egress_route_from``), through the VRF device and by the port, and judges the
    bound address's own device. An unbound one is asked as before, without a source. Fail-before:
    the bound connection's route was asked without its source."""
    lib = _EgressLib(source=b"10.0.0.7", device=b"rail0")
    monkeypatch.setattr(_remote_wake, "remote_library", lambda: lib)
    assert _remote_wake.egress_address("10.0.0.9", port=4791, oif="vrf_r1", src="10.0.0.7") == (
        "10.0.0.7",
        "rail0",
    )
    assert lib.queries == [(b"10.0.0.9", 4791, b"vrf_r1", b"10.0.0.7")]
    monkeypatch.setattr(_remote_wake, "path_rules", Mock(return_value=("rail0", ())))
    assert _REFUSED_EGRESS("10.0.0.9", "10.0.0.7", port=4791, oif="vrf_r1") is None
    assert lib.queries[-1] == (b"10.0.0.9", 4791, b"vrf_r1", b"10.0.0.7")
    _remote_wake.path_rules.assert_called_once_with("10.0.0.7", None)


@pytest.mark.parametrize(
    "code, refused",
    [
        (errno.ENETUNREACH, f"no path to 10.70.0.5 ({os.strerror(errno.ENETUNREACH)})"),
        (errno.ENODEV, "no network device holds or routes it"),
        (
            errno.EINVAL,
            f"not screened (niql_remote_egress_route_from: {os.strerror(errno.EINVAL)})",
        ),
    ],
    ids=["no_route", "not_a_device", "no_answer"],
)
def test_a_bound_connections_failed_route_query_refuses_it(monkeypatch, code, refused) -> None:
    """The route query of a connection bound inside its VRF fails: the screen refuses the
    connection as it refuses an unbound one's, and an unscreened answer names the query with the
    source. Fail-before: the bound connection's route was asked without its source."""
    lib = _EgressLib(result=-code)
    monkeypatch.setattr(_remote_wake, "remote_library", lambda: lib)
    assert _REFUSED_EGRESS("10.70.0.5", "172.16.1.5", oif="vrf_r1") == refused
    assert lib.queries == [(b"10.70.0.5", 0, b"vrf_r1", b"172.16.1.5")]


def test_a_kernel_without_the_tcp_route_query_logs_the_udp_answer_once(monkeypatch) -> None:
    """A kernel before 4.17 cannot look up a TCP route by port: NIQL answers with the route for
    the destination alone (1), which a connected UDP socket's source follows; the screen uses
    that answer, and the process says so once. Fail-before: there was no TCP query to fall back
    from, and nothing said which query answered."""
    from tensorrt_llm.logger import logger

    lib = _EgressLib(result=1)
    monkeypatch.setattr(_remote_wake, "remote_library", lambda: lib)
    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    _remote_wake._udp_route_query_noted.cache_clear()
    try:
        assert [_remote_wake.egress_address("10.0.0.9") for _ in range(2)] == [
            ("10.0.0.7", "rail0")
        ] * 2
    finally:
        _remote_wake._udp_route_query_noted.cache_clear()
    info.assert_called_once_with(
        "MPI idle notification: this kernel cannot route by TCP port (before 4.17); "
        "the route screen used the route for the destination alone"
    )


@pytest.mark.parametrize(
    "device, frontend, refused",
    [
        ("ib0", False, None),
        ("stor1", False, "storage, lnet on stor1"),
        ("front0", False, "default-route on front0"),
        ("front0", True, None),
        ("stor1", True, "storage, lnet on stor1"),
    ],
)
def test_an_unpinned_route_is_judged_by_the_device_it_leaves_through(
    monkeypatch, device, frontend, refused
) -> None:
    """A route's source address can sit on an allowed card while the route leaves through another
    device, such as a storage port: a rule or a route's preferred source names that address, or a
    VRF's table routes a connection bound inside it through another of its devices. The screen
    judges the device the route leaves through by the same rules, and refuses the route, naming
    that device; the front-end switch admits a front end there as it does for a source address.
    Fail-before ("stor1", "front0" without the switch): the screen judged the source's device
    alone and admitted the route; then it still did so for a connection bound inside its VRF."""
    flags = {"ib0": 0x0, "stor1": 0x60, "front0": 0x10}
    lib = _EgressLib(source=b"172.16.1.5", device=device.encode())

    def path_rules(root, address, netdev, size, out):
        netdev.value, out._obj.value = b"ib0", flags["ib0"]
        return 0

    def netdev_rules(root, netdev, out):
        out._obj.value = flags[netdev.decode()]
        return 0

    lib.path_rules, lib.netdev_rules = path_rules, netdev_rules
    monkeypatch.setattr(_remote_wake, "remote_library", lambda: lib)
    assert _REFUSED_EGRESS("10.70.0.5", None, frontend) == refused
    # Bound inside its VRF, the connection takes the VRF's route from the address it binds, asked
    # through the VRF device with that source.
    assert _REFUSED_EGRESS("10.70.0.5", "172.16.1.5", frontend, oif="vrf_r1") == refused
    assert lib.queries[-1] == (b"10.70.0.5", 0, b"vrf_r1", b"172.16.1.5")
    # A bound source without its VRF is judged by its own device alone: no route is asked for.
    asked = len(lib.queries)
    assert _REFUSED_EGRESS("10.70.0.5", "172.16.1.5", frontend) is None
    assert len(lib.queries) == asked


def test_a_route_device_whose_name_is_not_utf8_is_judged_by_its_own_bytes(monkeypatch) -> None:
    """NIQL names the device a route leaves through in bytes. Decoded with the file-system codec,
    the name reaches NIQL's rules as the same bytes, so a storage port with such a name is still
    refused, by its name. Fail-before: the device's name was decoded as UTF-8, and a name that is
    not raised UnicodeDecodeError out of the screen."""
    odd = b"stor\xff1"
    lib = _EgressLib(source=b"172.16.1.5", device=odd)
    judged = []

    def path_rules(root, address, netdev, size, out):
        netdev.value, out._obj.value = b"ib0", 0x0
        return 0

    def netdev_rules(root, netdev, out):
        judged.append(netdev)
        out._obj.value = 0x60 if netdev == odd else 0x0
        return 0

    lib.path_rules, lib.netdev_rules = path_rules, netdev_rules
    monkeypatch.setattr(_remote_wake, "remote_library", lambda: lib)
    assert _REFUSED_EGRESS("10.70.0.5", None, False) == f"storage, lnet on {os.fsdecode(odd)}"
    assert judged == [odd]


@pytest.mark.parametrize("shape, netdev", sorted(_RULES))
def test_never_rules_by_device_name_agree_with_the_rules_by_address(
    niql_path_rules, tmp_path, shape, netdev
) -> None:
    """NIQL judges a device named directly, such as the one a route leaves through, as it judges
    the device that holds an address."""
    root, _ = _host(tmp_path, shape)
    assert _remote_wake.netdev_rules(netdev, root) == _RULES[(shape, netdev)]


def test_a_route_through_a_never_device_is_refused_by_that_devices_name(
    niql_path_rules, tmp_path
) -> None:
    """Over NIQL's own rules on a host shape: a route whose source is ib0's address but which
    leaves through the storage port, or LNet's VLAN even with the front end allowed, is refused,
    naming that device; a device this host does not have cannot be judged, and is refused too."""
    root, addresses = _host(tmp_path, "ib-rails")

    def route(device):
        return lambda peer, **query: (addresses["ib0"], device)

    assert _REFUSED_EGRESS("172.16.1.9", None, False, root, route("ib0")) is None
    assert _REFUSED_EGRESS("10.30.0.9", None, False, root, route("stor1")) == (
        "storage, lnet on stor1"
    )
    assert _REFUSED_EGRESS("10.70.0.5", None, True, root, route("front0")) is None
    assert _REFUSED_EGRESS("10.70.0.5", None, True, root, route("front0.160")) == (
        "lnet on front0.160"
    )
    assert _REFUSED_EGRESS("10.70.0.5", None, False, root, route("eth9")).startswith(
        "the route's device eth9 is not screened (niql_remote_netdev_rules: "
    )


def _unscreened_answer(code: int) -> str:
    return f"not screened (niql_remote_egress_route: {os.strerror(code)})"


@pytest.mark.parametrize(
    "code, oif, refused",
    [
        (errno.ENETUNREACH, None, f"no path to 10.70.0.5 ({os.strerror(errno.ENETUNREACH)})"),
        (errno.ENODEV, "rail9", "no network device holds or routes it"),
        (errno.EADDRNOTAVAIL, None, _unscreened_answer(errno.EADDRNOTAVAIL)),
        (errno.EPROTO, None, _unscreened_answer(errno.EPROTO)),
    ],
    ids=["no_route", "not_a_device", "no_source_address", "no_answer"],
)
def test_a_failed_route_query_refuses_the_connection(monkeypatch, code, oif, refused) -> None:
    """NIQL's TCP route query fails: the screen refuses the connection as before. A peer without
    a route is named; a device that is not one, a route without a source address and a reply
    that is not an answer are unscreened. Fail-before: the screen took no device and asked
    NIQL's UDP query."""
    lib = _EgressLib(result=-code)
    monkeypatch.setattr(_remote_wake, "remote_library", lambda: lib)
    assert _REFUSED_EGRESS("10.70.0.5", oif=oif) == refused
    assert lib.queries == [(b"10.70.0.5", 0, None if oif is None else oif.encode())]


def test_what_niql_cannot_judge_is_refused(niql_path_rules, tmp_path, monkeypatch) -> None:
    root, addresses = _host(tmp_path, "ib-rails")
    assert _REFUSED_PATH("fe80::1", True, root) == "not IPv4, so not screened"


@pytest.mark.parametrize("code", [errno.ENETUNREACH, errno.EHOSTUNREACH])
def test_a_peer_without_a_path_is_refused_with_its_errno(code) -> None:
    """The leader's connection to a peer it has no path to is refused, naming the peer."""

    def unreachable(peer, **route):
        raise OSError(code, f"niql_remote_egress_tcp: {os.strerror(code)}")

    assert _REFUSED_EGRESS("10.70.0.5", egress=unreachable) == (
        f"no path to 10.70.0.5 ({os.strerror(code)})"
    )


def test_a_helper_that_cannot_load_refuses_every_socket(tmp_path, monkeypatch) -> None:
    """A helper that cannot load screens nothing, so no socket path is allowed."""

    def unloadable(path):
        raise OSError(f"{path}: undefined symbol: niql_remote_path_rules")

    monkeypatch.setattr(_remote_wake, "_load", unloadable)
    root, addresses = _host(tmp_path, "ib-rails")
    refused = _REFUSED_PATH(addresses["ib0"], True, root)
    assert refused.startswith("not screened (") and "niql_remote_path_rules" in refused
    assert (
        _REFUSED_EGRESS(
            "172.16.1.9", None, True, root, lambda peer, **route: (addresses["ib0"], "ib0")
        )
        == refused
    )


@pytest.mark.parametrize(
    "shape, front_end, card, address",
    [
        ("ib-rails", "198.51.100.5", "mlx5_0", "172.16.1.5"),
        ("roce-vrf", "198.51.100.41", "mlx5_8", "10.40.3.222"),
    ],
)
@pytest.mark.parametrize("remote", ["auto", "tcp"])
def test_a_front_end_map_entry_is_refused_and_tcp_takes_the_fabric_cards_address(
    niql_path_rules, monkeypatch, tmp_path, shape, front_end, card, address, remote
) -> None:
    """A follower on InfiniBand or RoCE rails whose map entry is the front end.

    The entry is refused: the card that holds it is the front end's, which the
    rule never admits. The follower's socket address is its fabric card's (its
    IPoIB address, or its rail function's), which NIQL's never rules pass on
    this host, so TCP has a fabric address too, also where every remote
    follower needs its socket (``TLLM_MPI_IDLE_NOTIFICATION_REMOTE=tcp``).
    """
    import functools
    from unittest.mock import MagicMock

    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    root, addresses = _host(tmp_path, shape)
    executor, comm, _ = _fake_mpi_world(
        monkeypatch,
        1,
        [["auto", "auto"], [remote, remote]],
        lambda failure: [(None, False), failure],
    )
    tiers = [runtime.WakeTier.REMOTE] * 2
    monkeypatch.setattr(runtime, "_select_wake_tiers", Mock(return_value=(tiers, None)))
    monkeypatch.setattr(runtime.socket, "gethostname", Mock(return_value="worker.example"))
    monkeypatch.setenv("TLLM_MPI_IDLE_NOTIFICATION_ADDRESSES", json.dumps({"worker": front_end}))
    monkeypatch.setattr(
        runtime.remote_wake,
        "refused_path",
        functools.partial(_REFUSED_PATH, sys_root=root),
    )
    monkeypatch.setattr(runtime.remote_wake, "gpu_pci_address", Mock(return_value="0002:81:00.0"))
    if shape == "ib-rails":
        fabric = _card(card, tier=2, netdevs=("ib0",))
    else:
        fabric = _card(card, link="roce", tier=2, address=address, netdevs=("rail1v0",))
    front = _card("mlx5_3", netdevs=("front0",), **dict(_FRONT_END, address=front_end))
    monkeypatch.setattr(
        runtime.remote_wake, "topology", Mock(return_value=_topology(fabric, front, choice=card))
    )
    # NIQL describes the InfiniBand rail's port with its IPoIB interface's address.
    _described(monkeypatch, {(fabric.device, fabric.port): addresses.get("ib0", "")})
    sockets = MagicMock()
    monkeypatch.setattr(runtime.socket, "socket", sockets)
    log = _log_levels(monkeypatch)
    result = runtime.prepare_idle_notification(executor)
    assert isinstance(result, IdleNotificationRuntime)
    assert (result._address, result._card[0]) == (address, card)
    # Nothing is bound here (NIQL's TCP endpoint binds the card's address at setup), and a refused
    # entry never is.
    sockets.return_value.__enter__.return_value.bind.assert_not_called()
    assert _address_lines(log) == [
        (
            "info",
            f"MPI idle notification: rank 1's socket address is {address}, from its card {card} "
            f"(tier 2); its address-map entry {front_end} is refused (on mlx5_3, not this rank's "
            "card: default-route)",
        )
    ]


@pytest.mark.parametrize("frontend", ["0", "1"])
def test_a_front_end_only_host_needs_the_operators_opt_in(
    niql_path_rules, monkeypatch, tmp_path, frontend
) -> None:
    """No fabric card, and one front end that also reaches the NFS and CIFS servers.

    A map entry that names the front end is refused, as without the opt-in.
    With it, the follower takes its route to the leader's host, which NIQL's
    never rules allow only because the opt-in allows the front end.
    """
    import functools

    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    root, addresses = _host(tmp_path, "front-end-only")
    # The leader's value counts: this follower leaves the switch unset.
    wakes = [
        (frontend, "leader"),
        (*_WAKE_DEFAULTS, "worker"),
    ]
    executor, comm, _ = _fake_mpi_world(
        monkeypatch,
        1,
        [["auto", "auto"], ["auto", "auto"], wakes],
        lambda failure: [(None, False), failure],
    )
    tiers = [runtime.WakeTier.REMOTE] * 2
    monkeypatch.setattr(runtime, "_select_wake_tiers", Mock(return_value=(tiers, None)))
    monkeypatch.setattr(runtime.socket, "gethostname", Mock(return_value="worker.example"))
    monkeypatch.setenv(
        "TLLM_MPI_IDLE_NOTIFICATION_ADDRESSES", json.dumps({"worker": "198.51.100.103"})
    )
    monkeypatch.setattr(
        runtime.remote_wake,
        "refused_path",
        functools.partial(_REFUSED_PATH, sys_root=root),
    )
    monkeypatch.setattr(runtime.remote_wake, "gpu_pci_address", Mock(return_value="0002:81:00.0"))
    # The host's one RDMA function is the front end's.
    front = _card("mlx5_0", netdevs=("front0",), **dict(_FRONT_END, address="198.51.100.103"))
    monkeypatch.setattr(
        runtime.remote_wake, "topology", Mock(return_value=_topology(front, why="default-route"))
    )
    _described(monkeypatch, {})
    monkeypatch.setattr(runtime.socket, "socket", Mock(side_effect=AssertionError("a socket")))
    monkeypatch.setattr(runtime.socket, "gethostbyname", Mock(return_value="198.51.100.1"))
    monkeypatch.setattr(runtime, "_route_source", Mock(return_value="198.51.100.103"))
    log = _log_levels(monkeypatch)
    result = runtime.prepare_idle_notification(executor)
    refused = (
        "its address-map entry 198.51.100.103 is refused (on mlx5_0, not this rank's card: "
        "default-route); no fabric card for its GPU (default-route)"
    )
    if frontend == "1":
        assert isinstance(result, IdleNotificationRuntime)
        assert (result._address, result._allow_frontend, result._card) == (
            "198.51.100.103",
            True,
            None,
        )
        assert _address_lines(log) == [
            (
                "info",
                "MPI idle notification: rank 1's socket address is 198.51.100.103, from its route "
                "to the leader's host leader (198.51.100.1), under "
                f"TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP=1; {refused}",
            )
        ]
    else:
        assert result is None
        runtime._route_source.assert_not_called()
        assert log.info.call_args_list[-1].args[0] == (
            f"MPI idle notification inactive (auto): rank 1: {refused}; "
            "TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP=1 allows the front end; keeping existing wait"
        )


def test_one_rdma_follower_and_one_tcp_follower_share_a_group(monkeypatch) -> None:
    """Follower 1's map entry was refused, so it has no socket address and receives over RDMA;
    follower 2 has no fabric card and reads its TCP channel on an allowed address."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    fabric = _FakeNiql(reasons={2: "not-fabric"})
    _use_fake_niql(monkeypatch, fabric)
    egress = Mock(return_value=None)
    monkeypatch.setattr(runtime.remote_wake, "refused_egress", egress)
    world = _ThreadWorld(3)
    tiers = [runtime.WakeTier.REMOTE] * 3

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(
            comm,
            "127.0.0.1" if rank == 2 else None,
            tiers,
            None,
            remote=("rdma", "tcp"),
            address_note="its socket address is on a never path (default-route on front0)"
            if rank == 1
            else None,
            addressless=(1,),
        )
        executor = _remote_executor(rank)
        with worker.worker(executor):
            notification = executor.request_broadcaster.idle_notification
            result = notification.count(
                rank,
                [],
                lambda count: comm.bcast(count),
                (lambda: ["request"]) if rank == 0 else None,
            )
        return worker.remote_transport, result

    results = _run_ranks(3, run)
    assert [transport for transport, _ in results] == ["rdma+tcp", "rdma", "tcp"]
    assert [result for _, result in results] == [(["request"], 1), ([], 1), ([], 1)]
    # The leader checked its connection to follower 2's address, then the port its listener took,
    # before it dialed.
    assert [(call.args, call.kwargs) for call in egress.call_args_list] == [
        (("127.0.0.1", None, False), {}),
        (("127.0.0.1", None, False), {"port": 40002}),
    ]
    assert all(channel.closed for channel in fabric.channels)


def test_a_refused_leader_path_keeps_the_existing_wait_not_zeromq_queue(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    fabric = _FakeNiql(reasons={2: "not-fabric"})
    _use_fake_niql(monkeypatch, fabric)
    monkeypatch.setattr(
        runtime.remote_wake, "refused_egress", Mock(return_value="default-route on front0")
    )
    _fake_zmq_queue(monkeypatch, Mock(side_effect=AssertionError("ZeroMqQueue used")))
    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    world = _ThreadWorld(3)
    tiers = [runtime.WakeTier.REMOTE] * 3

    def run(rank):
        _RANK.value = rank
        worker = IdleNotificationRuntime(
            world.comm(rank), "127.0.0.1" if rank else None, tiers, None, remote=("rdma", "tcp")
        )
        executor = _remote_executor(rank)
        executor._idle_notification_runtime = worker
        with worker.worker(executor):
            seen = (
                executor.request_broadcaster.idle_notification,
                executor._idle_notification_runtime,
            )
        return seen

    assert _run_ranks(3, run) == [(None, None)] * 3
    inactive = [call.args[0] for call in info.call_args_list if "inactive" in call.args[0]]
    # The screen by the port follower 2's listener took refuses it; the one without a port is
    # only logged.
    assert (
        inactive
        == [
            "MPI idle notification inactive (auto): remote follower 2 has neither RDMA nor a socket "
            "(rdma: not-fabric: no fabric evidence found; tcp: the leader's path to it is a never "
            "path by the port it listens on (default-route on front0)); keeping existing wait"
        ]
        * 3
    )


def test_the_front_end_switch_is_checked_on_every_rank_and_without_mpi(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    executor, comm, _ = _fake_mpi_world(
        monkeypatch,
        0,
        [["auto", "auto"], ["auto", "auto"], [_WAKE_DEFAULTS, ("yes",)]],
    )
    with pytest.raises(ValueError, match="front-end socket notices must be 0 or 1 on every rank"):
        runtime.prepare_idle_notification(executor)
    comm.Dup.assert_not_called()
    executor, comm, _ = _fake_mpi_world(monkeypatch, 0, [])
    executor.dist = object()
    monkeypatch.setenv("TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP", "on")
    with pytest.raises(ValueError, match="front-end socket notices must be 0 or 1"):
        runtime.prepare_idle_notification(executor)
    comm.allgather.assert_not_called()


def test_rdma_binding_structures_match_the_helper() -> None:
    import ctypes

    from tensorrt_llm._torch.pyexecutor import remote_wake

    lib = _remote_library_or_skip()
    assert lib.reason_name(0) == b"ok" and lib.transport_name(1) == b"verbs"
    # A TCP-only sending endpoint opens on any host; the helper reports the
    # sizes it copied, which equal its own structures' when they match ours.
    # Each buffer really has the 64 spare bytes its size claims, so a helper
    # whose structure has grown past ours writes into them, not past the end.
    options = remote_wake._DomainOptions(
        size=ctypes.sizeof(remote_wake._DomainOptions),
        transports=remote_wake._TCP,
        cpu=-1,
        comp_vector=-1,
        gid_index=-1,
        rnr_retry=-1,
        ack_timeout=-1,
        retry_cnt=-1,
    )
    domain, endpoint = ctypes.c_void_p(), ctypes.c_void_p()
    assert lib.domain_open(ctypes.byref(options), ctypes.byref(domain)) == 0
    try:
        info_buffer = (ctypes.c_uint8 * (ctypes.sizeof(remote_wake._Info) + 64))()
        info = remote_wake._Info.from_buffer(info_buffer)
        info.size = ctypes.sizeof(info_buffer)
        assert lib.domain_info(domain, ctypes.byref(info)) == 0
        assert info.size == ctypes.sizeof(remote_wake._Info), info.size
        assert lib.open_ep(domain, remote_wake._ROLE_SEND, None, ctypes.byref(endpoint)) == 0
        stats_buffer = (ctypes.c_uint8 * (ctypes.sizeof(remote_wake._Stats) + 64))()
        stats = remote_wake._Stats.from_buffer(stats_buffer)
        stats.size = ctypes.sizeof(stats_buffer)
        assert lib.stats_get(endpoint, ctypes.byref(stats)) == 0
        assert stats.size == ctypes.sizeof(remote_wake._Stats), stats.size
        assert lib.flush(endpoint, 0) == -errno.ENOTCONN
    finally:
        if endpoint.value is not None:
            lib.close(endpoint)
        lib.domain_close(domain)


def test_rdma_domain_without_its_helper_says_so(monkeypatch, tmp_path) -> None:
    from tensorrt_llm._torch.pyexecutor import remote_wake

    monkeypatch.setenv("TLLM_REMOTE_WAKE_LIBRARY", str(tmp_path / "missing.so"))
    with pytest.raises(remote_wake.RdmaUnavailable) as raised:
        remote_wake.RdmaDomain("127.0.0.1", receiver=True)
    assert raised.value.reason == "no-helper"


def test_rdma_domain_says_why_verbs_cannot_serve(tmp_path) -> None:
    from tensorrt_llm._torch.pyexecutor import remote_wake

    _remote_library_or_skip()
    with pytest.raises(remote_wake.RdmaUnavailable) as raised:
        remote_wake.RdmaDomain(
            "127.0.0.1", receiver=True, verbs_lib=str(tmp_path / "libibverbs.so.1")
        )
    # The memlock check comes first; without the header at build time the
    # helper has no VERBS backend at all.
    assert raised.value.reason in ("library", "memlock", "not-built")


def _channel_on(lib):
    import ctypes

    from tensorrt_llm._torch.pyexecutor import remote_wake

    channel = object.__new__(remote_wake.Channel)
    channel._lib, channel._ep = lib, ctypes.c_void_p(1)
    return channel


@pytest.mark.parametrize(
    "result, finish, calls",
    [
        (0, 0, []),
        (20, 0, ["send_complete"]),
        (-errno.EAGAIN, 0, ["send_by"]),
        (-errno.EAGAIN, 20, ["send_by", "send_complete"]),
    ],
    ids=["whole", "torn", "refused", "refused_then_torn"],
)
def test_a_channel_sends_without_waiting_then_finishes_what_is_left(
    monkeypatch, result, finish, calls
) -> None:
    """D-4: one send that never waits; a TCP frame the kernel took none of goes by
    niql_remote_send_by, and one left torn by either send is finished by niql_remote_send_complete,
    the rest before anything else. Every call that can wait has the one deadline, _FINISH_S away.
    Fail-before: they waited with no deadline."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    monkeypatch.setattr(remote_wake, "time", SimpleNamespace(monotonic=lambda: 100.0))
    lib = _SendLib(result, finish, complete=0)
    _channel_on(lib).send(b"sealed notice")
    assert [call[0] for call in lib.calls] == ["send_nowait", *calls]
    assert lib.calls[0][1] == b"sealed notice"
    deadline = int((100.0 + remote_wake._FINISH_S) * 1e9)
    assert [call[-1] for call in lib.calls[1:]] == [deadline] * len(calls)
    if "send_by" in calls:
        assert lib.calls[1][1] == b"sealed notice"  # the whole frame, on the path that can wait


@pytest.mark.parametrize(
    "result, finish, complete, error",
    [
        (-errno.ECONNRESET, 0, 0, ConnectionResetError),
        (-errno.EAGAIN, -errno.EAGAIN, 0, BlockingIOError),
        (20, 0, -errno.ETIMEDOUT, TimeoutError),
        (-errno.EAGAIN, -errno.ETIMEDOUT, 0, TimeoutError),
        (-errno.EAGAIN, 20, -errno.ETIMEDOUT, TimeoutError),
    ],
    ids=[
        "failed",
        "rdma_queue_full",
        "torn_past_deadline",
        "refused_past_deadline",
        "refused_then_torn_past_deadline",
    ],
)
def test_a_channel_send_raises_what_it_cannot_send(result, finish, complete, error) -> None:
    """A failed endpoint raises at once; an RDMA send queue that is still full raises too, since
    niql_remote_send_by returns -EAGAIN again (VERBS never waits). A TCP frame not sent whole by
    its deadline raises TimeoutError: one torn, one with nothing of it written, or one that
    niql_remote_send_by left torn and niql_remote_send_complete could not finish by then."""
    lib = _SendLib(result, finish, complete)
    with pytest.raises(error):
        _channel_on(lib).send(b"sealed notice")


def test_the_send_keeps_the_gil_and_what_finishes_it_releases_it() -> None:
    """niql_remote_send_nowait never waits, so it keeps the GIL (ctypes.PyDLL), as the node
    publish does; niql_remote_send_by and niql_remote_send_complete can wait, so they release it.
    niql_remote_send_by returns an int64, as niql_remote_send_nowait does (> 0: bytes of a torn
    frame). niql_remote_send, which waits with no deadline, is not bound."""
    import ctypes

    from tensorrt_llm._torch.pyexecutor import remote_wake

    releases = {name: entry[2] for name, entry in remote_wake._SIGNATURES.items()}
    assert releases["niql_remote_send_nowait"] is False
    assert releases["niql_remote_send_by"] is True
    assert releases["niql_remote_send_complete"] is True
    assert "niql_remote_send" not in releases
    assert remote_wake._SIGNATURES["niql_remote_send_by"][0] is ctypes.c_int64


class _InfoLib:
    """NIQL's ``niql_remote_info`` for one channel: an RDMA endpoint when ``tcp_pin`` is 0, else a
    TCP endpoint whose pin is ``tcp_pin`` for the reason ``why``."""

    def __init__(self, tcp_pin: int, why: int) -> None:
        self.tcp_pin, self.why = tcp_pin, why

    def info_get(self, ep, out) -> int:
        info = out._obj
        info.transport = 2 if self.tcp_pin else 1
        info.tcp_pin, info.tcp_pin_why = self.tcp_pin, self.why
        return 0

    def transport_name(self, transport: int) -> bytes:
        return {1: b"verbs", 2: b"tcp"}[transport]


@pytest.mark.parametrize("pair", ["loads", "refused"])
@pytest.mark.parametrize(
    "tcp_pin, why, name",
    [(0, 0, ""), (1, 0, "ok"), (-1, 10, "connect")],
    ids=["rdma", "pinned", "fell_back"],
)
def test_channel_info_reads_the_pin_reason_only_when_a_pin_was_asked(
    monkeypatch, pair, tcp_pin, why, name
) -> None:
    """An endpoint that asked for no pin, every RDMA endpoint among them, never loads the pair
    library, so a helper whose pair library this build refuses still opens RDMA followers. An
    asked pin's reason is best-effort: its number when the pair library is refused."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    names = {0: b"ok", 10: b"connect"}
    library = (
        Mock(return_value=SimpleNamespace(pair_pin_why_name=names.__getitem__))
        if pair == "loads"
        else Mock(side_effect=OSError("the helper's pair library is refused"))
    )
    monkeypatch.setattr(remote_wake, "pair_library", library)

    info = _channel_on(_InfoLib(tcp_pin, why)).info()

    assert info["transport"] == ("tcp" if tcp_pin else "verbs")
    assert info["tcp_pin"] == tcp_pin
    if tcp_pin:
        assert info["tcp_pin_why"] == (name if pair == "loads" else str(why))
    else:
        assert info["tcp_pin_why"] == "" and library.call_count == 0

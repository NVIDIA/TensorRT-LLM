# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Idle notices for followers on other nodes (``WakeTier.REMOTE``).

A remote follower's waiting thread waits on its own channel, so a notice costs
one thread wake on the follower; with ``ZeroMqQueue`` the same notice wakes the
leader's I/O thread, then the follower's I/O thread, then the follower's
thread. The leader sends each notice from its own thread. A follower's channel
(``Channel``) is one NIQL endpoint (``niql_remote``, built into
``libth_common.so``) on one of two transports:

RDMA (``RdmaDomain``)
    A reliable-connected queue pair. The follower's receive completions raise
    the completion vector whose interrupt targets a CPU the follower may run
    on, and its thread sleeps on that vector's channel pinned to that CPU, so
    the NIC's interrupt wakes it where it sleeps: one CPU leaves idle per
    notice. A thread pinned to another CPU after its channel opened sleeps
    where it is instead, and the interrupt wakes it there. The queue pairs
    grant no remote memory access: a peer can only send into receives the
    follower posted.
TCP (``TcpDomain``)
    A connection between the follower's socket address, by default its RDMA
    card's IPv4 address (``card_address``), and the leader's own card's
    address on that rail. The follower's thread waits in NIQL's receive; the
    receive interrupt lands on a CPU the NIC chooses, so a notice can still
    make two CPUs leave idle. NIQL admits only the connection that presents
    the follower's admission token, binds an address that only a VRF holds
    inside that VRF, and, where NIQL's verdict for the pair pins it, binds
    both ends to their cards' network devices (``Channel``'s
    ``bind_device``; a card in a VRF is pinned by its VRF, and ``pinned``
    tells NIQL so), falling back to the plain path if the pinned one fails.

Both transports take NIQL's wake group alike, and both can be measured
against each other (``measure``, ``measure_answer``).

A notice is a fixed 48-byte record: 16 bytes (magic, epoch, ready bit, count)
followed by an HMAC-SHA256 over them with the follower's own key. The follower
checks the MAC in constant time before it parses anything, and nothing is
deserialized.

Setup is collective in the caller. A follower opens a receiving endpoint and
draws a MAC key; its endpoint blob (which carries a TCP endpoint's admission
token) and key reach the leader only through the MPI bootstrap, the leader
returns its own blob, and both connect. A sealed hello then proves that the
path delivers and authenticates.

A completed exchange flushes each sending channel before it closes it:
destroying a queue pair drops sends the NIC has not finished.

A TCP channel's notices never take a front-end, management or storage path:
the network device that holds a follower's address, the one that holds the
address the leader's connection to it leaves from, and the one that
connection's route leaves through must meet none of NIQL's never rules
(``niql_remote_path_rules`` and ``niql_remote_netdev_rules``: a default route,
a mounted network file system's server reached through it, or a name in
LNet's networks), as an RDMA card must not. An address NIQL cannot judge, IPv6 included, is refused. An
operator may allow the front end, a device that carries a default route and is
not LNet's (``refused_path``'s ``allow_frontend``).
"""

import ctypes
import errno
import functools
import hmac
import ipaddress
import os
import socket
import struct
import time
import types
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .cpu_wake import _DEFAULT_LIBRARY as _TH_COMMON_LIBRARY
from .cpu_wake import bind_native
from .idle_notification import Notice

NOTICE_BYTES = 48
KEY_BYTES = 32
# magic, epoch (modulo 2**32), ready, three zero bytes, count code (0: no count; else count + 1)
_RECORD = struct.Struct("<4sIB3sI")
_NOTICE_MAGIC = b"TIN1"
_HELLO_MAGIC = b"TIH1"
# The group pace's records (pace_record): the leader's go and a follower's relay.
_GO_MAGIC = b"TIG1"
_RELAY_MAGIC = b"TIR1"
_PAD = bytes(3)
_EPOCHS = 1 << 32
# Linux's get-interface-address ioctl: an interface's first IPv4 address.
_GET_IFACE_ADDR_IOCTL = 0x8915


def _interface_addresses() -> dict[str, str]:
    """Each interface's first IPv4 address (Linux's get-interface-address ioctl); others are left out."""
    import fcntl

    out = {}
    try:
        names = [name for _, name in socket.if_nameindex()]
    except OSError:
        return out
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        for name in names:
            try:
                request = struct.pack("256s", name.encode()[:15])
                reply = fcntl.ioctl(probe.fileno(), _GET_IFACE_ADDR_IOCTL, request)
            except OSError:
                continue
            out[name] = socket.inet_ntoa(reply[20:24])
    return out


# NIQL's never rules (niql_remote.h: NIQL_REMOTE_CF_DEFAULT_ROUTE, _STORAGE and _LNET): the rules its
# topology applies to an RDMA card's network devices, applied by niql_remote_path_rules to the path
# of one IPv4 address. NIQL_REMOTE_CF_UNCHECKED: a storage check that concerns the path could not
# run (the scan could not hold every file system's server), so NIQL cannot say it meets none.
NEVER_RULES = ("default-route", "storage", "lnet")
UNCHECKED = "unchecked"
_NEVER_FLAGS = ((0x10, "default-route"), (0x20, "storage"), (0x40, "lnet"), (0x10000, UNCHECKED))


class _Egress(ctypes.Structure):
    """``niql_remote_egress`` (niql_remote.h, ABI 2.6): a TCP route's source and output device."""

    _fields_ = [("size", ctypes.c_uint32), ("src", ctypes.c_char * 16), ("dev", ctypes.c_char * 16)]


_PATH_SIGNATURES = {
    # name: (restype, argtypes, releases the GIL): /proc reads and a route lookup, at setup only.
    "niql_remote_path_rules": (
        ctypes.c_int32,
        [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
        ],
        True,
    ),
    # NIQL ABI 2.6: a network device's never rules, by its name.
    "niql_remote_netdev_rules": (
        ctypes.c_int32,
        [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint32)],
        True,
    ),
    # NIQL ABI 2.6: the kernel's route for TCP, by protocol and port (and a device), with the
    # device it leaves through; 1 on a kernel before 4.17, which NIQL answers with the route for
    # the destination alone.
    "niql_remote_egress_route": (
        ctypes.c_int32,
        [ctypes.c_char_p, ctypes.c_uint16, ctypes.c_char_p, ctypes.POINTER(_Egress)],
        True,
    ),
    # NIQL ABI 2.7: the same route, asked with the source address a socket binds, so a policy rule
    # that selects by source applies too.
    "niql_remote_egress_route_from": (
        ctypes.c_int32,
        [
            ctypes.c_char_p,
            ctypes.c_uint16,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.POINTER(_Egress),
        ],
        True,
    ),
}


def path_rules(address: str, sys_root: str | None = None) -> tuple[str, tuple[str, ...]]:
    """The network device an IPv4 address's path takes, and the never rules it meets.

    NIQL's ``niql_remote_path_rules``: the device that holds ``address`` on this
    host, else the device the main routing table's longest matching route takes
    it through, judged by the rules NIQL's topology applies to an RDMA card's
    devices: ``default-route`` (it carries a default route), ``storage`` (the
    main table reaches a mounted network file system's server through it) and
    ``lnet`` (LNet's networks name it). The route branch reads the main table
    only, without policy rules or VRF tables, so :func:`refused_egress` judges a
    connection by the source address the kernel picks for it.

    Args:
        address: An IPv4 address.
        sys_root: A root for the ``/proc`` and ``/sys`` reads (tests). With one,
            the addresses this host holds come from its ``niql-ifaddrs`` file
            (``name a.b.c.d`` lines) when that exists.

    Returns:
        The device's name, and the rules it meets in ``NEVER_RULES`` order,
        then ``UNCHECKED`` when a storage check that concerns the path could
        not run.

    Raises:
        OSError: The helper cannot be loaded (:func:`remote_library`), or the
            address cannot be judged: ``ENODEV`` when no device holds or
            routes it, ``EAFNOSUPPORT`` for IPv6, ``EINVAL`` otherwise.
    """
    lib = remote_library()
    netdev = ctypes.create_string_buffer(64)
    flags = ctypes.c_uint32(0)
    _check(
        lib.path_rules(
            None if sys_root is None else sys_root.encode(),
            address.encode(),
            netdev,
            len(netdev),
            ctypes.byref(flags),
        ),
        "niql_remote_path_rules",
    )
    return netdev.value.decode(), tuple(name for bit, name in _NEVER_FLAGS if flags.value & bit)


def netdev_rules(netdev: str, sys_root: str | None = None) -> tuple[str, ...]:
    """The never rules the network device ``netdev`` meets, judged by its name.

    NIQL's ``niql_remote_netdev_rules``: the rules :func:`path_rules` applies to
    the device it finds for an address, for a device named directly, such as
    the one a route leaves through (:func:`egress_address`), which need not hold
    an address. NIQL judges both with the same code, so the two agree on a
    device.

    Args:
        netdev: A network device's name.
        sys_root: A root for the ``/proc`` and ``/sys`` reads (tests), as for
            :func:`path_rules`.

    Returns:
        The rules it meets in ``NEVER_RULES`` order, then ``UNCHECKED`` when a
        storage check that concerns it could not run.

    Raises:
        OSError: The helper cannot be loaded (:func:`remote_library`), or this
            host has no network device of that name (``ENODEV``).
    """
    lib = remote_library()
    flags = ctypes.c_uint32(0)
    _check(
        lib.netdev_rules(
            None if sys_root is None else sys_root.encode(), netdev.encode(), ctypes.byref(flags)
        ),
        "niql_remote_netdev_rules",
    )
    return tuple(name for bit, name in _NEVER_FLAGS if flags.value & bit)


def egress_address(
    peer: str, port: int = 0, oif: str | None = None, src: str | None = None
) -> tuple[str, str]:
    """The IPv4 source address the kernel picks for a TCP connection to ``peer``, and its device.

    NIQL's ``niql_remote_egress_route``: the kernel's route lookup for TCP to
    ``peer`` (and ``port``, 0 for none; through the network device ``oif`` when
    given), policy routing included, so a rule that selects by protocol or port
    applies too. With ``src``, the address a socket binds, the lookup carries
    that source (NIQL's ``niql_remote_egress_route_from``), so a rule that
    selects by source applies as it does to the bound socket. The device is the
    one the route leaves through, which need not hold the source address: a
    rule or a route's preferred source can name another device's address. A
    kernel before Linux 4.17 cannot look up a route by protocol and port: NIQL
    then answers with the route for the destination alone, which a connected
    UDP socket's local address follows, and the first such answer is logged.

    Returns:
        ``(source, device)``.

    Raises:
        OSError: The helper cannot be loaded (:func:`remote_library`), ``oif``
            is not a network device (``ENODEV``), or no route reaches ``peer``.
    """
    lib = remote_library()
    out = _Egress(size=ctypes.sizeof(_Egress))
    device = None if oif is None else oif.encode()
    if src is None:
        found = lib.egress_route(peer.encode(), port, device, ctypes.byref(out))
        _check(found, "niql_remote_egress_route")
    else:
        found = lib.egress_route_from(peer.encode(), port, device, src.encode(), ctypes.byref(out))
        _check(found, "niql_remote_egress_route_from")
    if found == 1:
        _udp_route_query_noted()
    return out.src.decode(), out.dev.decode()


@functools.cache
def _udp_route_query_noted() -> None:
    """Log, once per process, that the route screen took the destination's route alone."""
    from tensorrt_llm.logger import logger

    logger.info(
        "MPI idle notification: this kernel cannot route by TCP port (before 4.17); "
        "the route screen used the route for the destination alone"
    )


def _unscreened(error: OSError) -> str:
    """Why an address could not be judged; a socket's notices then do not use it."""
    if error.errno == errno.ENODEV:
        return "no network device holds or routes it"
    if error.errno == errno.EAFNOSUPPORT:
        return "not IPv4, so not screened"
    return f"not screened ({error.strerror or error})"


def _refusal(netdev: str, rules: tuple[str, ...], allow_frontend: bool) -> str | None:
    if not rules:
        return None
    if allow_frontend and "default-route" in rules and not {"lnet", UNCHECKED} & set(rules):
        return None
    return f"{', '.join(rules)} on {netdev}"


def refused_path(
    address: str, allow_frontend: bool = False, sys_root: str | None = None
) -> str | None:
    """Why a socket's notices may not use this host's ``address``, or ``None`` if they may.

    The device that holds the address (:func:`path_rules`) must meet none of
    NIQL's never rules. With ``allow_frontend``, a device that carries a
    default route and is not LNet's (the front end, which may also reach file
    servers) is allowed; a storage-only or LNet device never is. An address
    NIQL cannot judge is refused, and so is a path whose storage check could
    not run (``UNCHECKED``), even with ``allow_frontend``.

    Returns:
        The rules the device meets and its name, e.g. ``"default-route,
        storage on eth0"``, or why the address could not be judged.
    """
    try:
        netdev, rules = path_rules(address, sys_root)
    except OSError as error:
        return _unscreened(error)
    return _refusal(netdev, rules, allow_frontend)


def refused_egress(
    peer: str,
    local: str | None = None,
    allow_frontend: bool = False,
    sys_root: str | None = None,
    egress: Callable[..., str] | None = None,
    *,
    port: int = 0,
    oif: str | None = None,
) -> str | None:
    """Why a connection to ``peer`` may not leave this host, or ``None`` if it may.

    It leaves from ``local`` when the socket binds that address (inside its
    VRF, or with a pin's device), else from the source address the kernel
    picks for a TCP connection to ``peer`` (:func:`egress_address`, by
    ``port`` and through ``oif`` when given, policy routing included), through
    the device that route names. A socket bound to ``local`` and to the device
    ``oif`` routes by any rule that selects by its source, and inside the VRF
    device ``oif`` by that VRF's table, which can leave through any device of
    the VRF: its route is the kernel's TCP route through ``oif`` from
    ``local``. The device that holds the source
    address is judged as in :func:`refused_path`, and so is the device the
    route leaves through where it is another one (:func:`netdev_rules`): a
    refusal of either refuses, naming its device. A peer this host has no path
    to is refused as ``no path to <peer> (<errno text>)``.

    Args:
        oif: The device the socket binds: a pin's device, with the address the
            pinned socket binds as ``local``, or with ``local``, the VRF device
            that holds it. Without ``local``, the route through ``oif`` takes
            the source the kernel picks, which a route's preferred source can
            make another device's address. Without ``oif``, a bound ``local``
            is judged by its own device alone.
        egress: Stands in for :func:`egress_address` (tests).
    """
    device = ""
    try:
        if local is not None:
            source = local
            if oif:
                _, device = (egress or egress_address)(peer, port=port, oif=oif, src=local)
        else:
            source, device = (egress or egress_address)(peer, port=port, oif=oif)
    except OSError as error:
        if error.errno in (errno.ENETUNREACH, errno.EHOSTUNREACH):
            return f"no path to {peer} ({os.strerror(error.errno)})"
        return _unscreened(error)
    try:
        netdev, rules = path_rules(source, sys_root)
    except OSError as error:
        return _unscreened(error)
    refused = _refusal(netdev, rules, allow_frontend)
    if refused is not None or not device or device == netdev:
        return refused
    try:
        rules = netdev_rules(device, sys_root)
    except OSError as error:
        return f"the route's device {device} is not screened ({error.strerror or error})"
    return _refusal(device, rules, allow_frontend)


def new_key() -> bytes:
    """A random per-follower MAC key."""
    return os.urandom(KEY_BYTES)


def notice_record(epoch: int, ready: bool, count: int | None) -> bytes:
    """The 16 bytes of a notice, before its MAC."""
    code = 0 if count is None else count + 1
    if not 0 <= code < _EPOCHS:
        raise ValueError("Idle-request count does not fit a remote notice")
    return _RECORD.pack(_NOTICE_MAGIC, epoch % _EPOCHS, int(ready), _PAD, code)


def seal(key: bytes, record: bytes) -> bytes:
    """The record and its HMAC-SHA256 with ``key``: what crosses the wire."""
    return record + hmac.digest(key, record, "sha256")


def hello_record() -> bytes:
    """The record of the setup hello that proves a new channel delivers."""
    return _RECORD.pack(_HELLO_MAGIC, 0, 0, _PAD, 0)


def open_hello(key: bytes, data: bytes) -> None:
    """Verify a sealed setup hello.

    Raises:
        RuntimeError: The MAC does not match.
        ValueError: The record is not a hello.
    """
    if len(data) != NOTICE_BYTES:
        raise ValueError("Invalid idle notification hello")
    record = data[: _RECORD.size]
    if not hmac.compare_digest(hmac.digest(key, record, "sha256"), data[_RECORD.size :]):
        raise RuntimeError("HMAC verification failed")
    if record != hello_record():
        raise ValueError("Invalid idle notification hello")


def pace_record(go: bool, epoch: int) -> bytes:
    """The 16 bytes of a group pace's go (leader to follower) or relay (follower to leader)."""
    return _RECORD.pack(_GO_MAGIC if go else _RELAY_MAGIC, epoch % _EPOCHS, 0, _PAD, 0)


def open_pace(key: bytes, data: bytes, go: bool) -> int:
    """Verify a sealed go or relay; returns its pace epoch, modulo 2**32.

    Raises:
        RuntimeError: The MAC does not match (checked first, in constant time).
        ValueError: The record is not of that kind.
    """
    if len(data) != NOTICE_BYTES:
        raise ValueError("Invalid group pace record")
    record = data[: _RECORD.size]
    if not hmac.compare_digest(hmac.digest(key, record, "sha256"), data[_RECORD.size :]):
        raise RuntimeError("HMAC verification failed")
    magic, field, flags, pad, code = _RECORD.unpack(record)
    if magic != (_GO_MAGIC if go else _RELAY_MAGIC) or pad != _PAD or flags or code:
        raise ValueError("Invalid group pace record")
    return field


def open_notice(key: bytes, data: bytes, epoch: int) -> Notice:
    """Verify and decode one notice for ``epoch``.

    Raises:
        RuntimeError: The MAC does not match (checked first, in constant time).
        ValueError: The record is malformed or carries another epoch.
    """
    if len(data) != NOTICE_BYTES:
        raise ValueError("Invalid idle-request notification")
    record = data[: _RECORD.size]
    if not hmac.compare_digest(hmac.digest(key, record, "sha256"), data[_RECORD.size :]):
        raise RuntimeError("HMAC verification failed")
    magic, field, ready, pad, code = _RECORD.unpack(record)
    if magic != _NOTICE_MAGIC or pad != _PAD or ready > 1:
        raise ValueError("Invalid idle-request notification")
    if field != epoch % _EPOCHS:
        raise ValueError("Out-of-order idle-request notification")
    return epoch, bool(ready), None if code == 0 else code - 1


# ---------------------------------------------------------------------- RDMA
_LIBRARY_ENV = "TLLM_REMOTE_WAKE_LIBRARY"
_VERBS, _TCP = 1, 4
_ROLE_SEND, _ROLE_RECV = 1, 2
_ROLE_WAKE = 4  # with SEND or RECV: a wake-only endpoint (NIQL 1.0.0-rc8.9)
_F_AFFINE_ONLY, _F_NUMA_ONLY, _F_PARK_ON_IRQ_CPU = 1, 2, 4
# With no device, a receiver opens niql_remote_topology()'s choice: a fabric card on its GPU's NUMA
# node. A card is a fabric card on positive evidence (InfiniBand, a RoCE
# netdev in a VRF, a card the job's NCCL_IB_HCA or UCX_NET_DEVICES names, or its GPU's card behind a
# shared PCIe switch, which comes first), and never when a netdev of it carries a default route,
# reaches a mounted file system's server or is LNet's; a job list only narrows the choice.
_F_FABRIC = 8
_FOREVER = (1 << 64) - 1
# How long a send may take to finish a frame that the kernel did not take whole. A live follower
# has at most one notice unread (each idle round starts with a collective that it joins), so a
# frame still unsent this long after means that the follower stopped reading.
_FINISH_S = 10.0
_MAX_MESSAGE = 64
_BLOB_BYTES = 512


class _DomainOptions(ctypes.Structure):
    """``niql_remote_domain_opts`` (niql_remote.h)."""

    _fields_ = [
        ("size", ctypes.c_uint32),
        ("transports", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("flags_set", ctypes.c_uint32),
        ("cpu", ctypes.c_int32),
        ("comp_vector", ctypes.c_int32),
        ("device", ctypes.c_char_p),
        ("port", ctypes.c_int32),
        ("gid_index", ctypes.c_int32),
        ("local_ip", ctypes.c_char_p),
        ("max_msg", ctypes.c_uint32),
        ("recv_depth", ctypes.c_uint32),
        ("send_depth", ctypes.c_uint32),
        ("rnr_retry", ctypes.c_int32),
        ("ack_timeout", ctypes.c_int32),
        ("retry_cnt", ctypes.c_int32),
        ("verbs_lib", ctypes.c_char_p),
        ("sys_root", ctypes.c_char_p),
        # NIQL ABI 1.4 (appended).
        ("gpu_pci", ctypes.c_char_p),
        ("devices", ctypes.c_char_p),
        # NIQL ABI 1.8 (appended): the card rule, 0 for the library's default.
        ("rule", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


# niql_remote_ep_opts.flags (NIQL ABI 2.1): NIQL_REMOTE_EP_PIN, the pair's tcp_pin is 1.
_EP_PIN = 0x1
# NIQL_REMOTE_EP_PIN_STRICT: a dialing end whose pinned connection fails never takes the plain
# path; its connect fails instead. A library without the flag refuses it at open, as any flag.
_EP_PIN_STRICT = 0x2


class _EndpointOptions(ctypes.Structure):
    """``niql_remote_ep_opts`` (niql_remote.h, ABI 2.1): an endpoint's TCP pin and its flags."""

    _fields_ = [
        ("size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("bind_device", ctypes.c_char_p),
    ]


class _Info(ctypes.Structure):
    """``niql_remote_info`` (niql_remote.h)."""

    _fields_ = [
        ("size", ctypes.c_uint32),
        ("transport", ctypes.c_int32),
        ("connected", ctypes.c_int32),
        ("failure", ctypes.c_int32),
        ("verbs_reason", ctypes.c_int32),
        ("verbs_errno", ctypes.c_int32),
        ("tcp_reason", ctypes.c_int32),
        ("chosen_reason", ctypes.c_int32),
        ("device", ctypes.c_char * 64),
        ("port", ctypes.c_int32),
        ("gid_index", ctypes.c_int32),
        ("link_layer", ctypes.c_int32),
        ("comp_vector", ctypes.c_int32),
        ("irq", ctypes.c_int32),
        ("irq_cpu", ctypes.c_int32),
        ("cpu", ctypes.c_int32),
        ("affine", ctypes.c_int32),
        ("device_numa", ctypes.c_int32),
        ("cpu_numa", ctypes.c_int32),
        ("max_inline", ctypes.c_uint32),
        ("max_msg", ctypes.c_uint32),
        ("mtu", ctypes.c_uint32),
        ("memlock_kib", ctypes.c_uint32),
        ("park_cpu", ctypes.c_int32),
        # NIQL ABI 1.4 (appended).
        ("fabric_tier", ctypes.c_int32),
        ("fabric_why", ctypes.c_int32),
        # NIQL ABI 1.11 (appended): the TCP pin of an endpoint NIQL opened.
        ("tcp_pin", ctypes.c_int32),
        ("tcp_pin_why", ctypes.c_int32),
        ("tcp_dev", ctypes.c_char * 32),
        # NIQL rc8.26.3 (appended): a receiving TCP endpoint's listener ports, 0 for none.
        ("tcp_port", ctypes.c_uint32),
        ("tcp_pin_port", ctypes.c_uint32),
    ]


_STATS = (
    "sends send_signaled send_reaped send_full recvs waits fast recheck_ready arms "
    "sleeps events spurious acks timeouts timeouts_with_work interrupted hangups errors "
    "parks_pinned pin_errors flushes flush_markers markers parks_skipped live_probes live_failures "
    "sends_torn tails_completed"
).split()


class _Stats(ctypes.Structure):
    """``niql_remote_stats`` (niql_remote.h)."""

    _fields_ = [("size", ctypes.c_uint32), ("reserved", ctypes.c_uint32)] + [
        (name, ctypes.c_uint64) for name in _STATS
    ]


_SIGNATURES = {
    # name: (restype, argtypes, releases the GIL)
    "niql_remote_domain_open": (
        ctypes.c_int32,
        [ctypes.POINTER(_DomainOptions), ctypes.POINTER(ctypes.c_void_p)],
        True,
    ),
    "niql_remote_domain_close": (ctypes.c_int32, [ctypes.c_void_p], False),
    "niql_remote_domain_info": (ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(_Info)], False),
    "niql_remote_domain_offers": (ctypes.c_uint32, [ctypes.c_void_p], False),
    "niql_remote_open_ep": (
        ctypes.c_int32,
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
        False,
    ),
    "niql_remote_local_info": (
        ctypes.c_int32,
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)],
        False,
    ),
    "niql_remote_connect": (
        ctypes.c_int32,
        [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64],
        True,
    ),
    "niql_remote_close": (ctypes.c_int32, [ctypes.c_void_p], False),
    # A notice's send keeps the GIL (it never waits); what it leaves goes by calls that can wait.
    "niql_remote_send_nowait": (
        ctypes.c_int64,
        [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32],
        False,
    ),
    "niql_remote_send_complete": (ctypes.c_int32, [ctypes.c_void_p, ctypes.c_uint64], True),
    # NIQL ABI 2.1: a frame that the nonblocking send did not take, sent by a deadline. As with
    # niql_remote_send_nowait, a result > 0 means torn (here, at the deadline).
    "niql_remote_send_by": (
        ctypes.c_int64,
        [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint64],
        True,
    ),
    "niql_remote_recv": (
        ctypes.c_int32,
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint64,
        ],
        True,
    ),
    "niql_remote_flush": (ctypes.c_int32, [ctypes.c_void_p, ctypes.c_uint64], True),
    # A receiver waiting in the caller's poll set: arm, poll wait_fd, then recv with NIQL_NO_WAIT.
    "niql_remote_arm": (ctypes.c_int32, [ctypes.c_void_p], False),
    "niql_remote_wait_fd": (ctypes.c_int, [ctypes.c_void_p], False),
    "niql_remote_info_get": (ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(_Info)], False),
    "niql_remote_stats_get": (ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(_Stats)], False),
    "niql_remote_reason_name": (ctypes.c_char_p, [ctypes.c_int32], False),
    "niql_remote_transport_name": (ctypes.c_char_p, [ctypes.c_int32], False),
    # The measure: both sides wait out its steps for the whole call (MEASURE_STEPS probe gaps).
    "niql_remote_measure_time2": (
        ctypes.c_int32,
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
        True,
    ),
    "niql_remote_measure_answer2": (
        ctypes.c_int32,
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p],
        True,
    ),
    "niql_remote_measure_describe": (
        ctypes.c_int32,
        [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t],
        False,
    ),
}


@functools.cache
def _load(path: str) -> types.SimpleNamespace:
    # Every function bound here is needed, the path rules and the topology too, so a helper that
    # lacks one is refused whole, naming that export (bind_native). The newest is the TCP route
    # query by source address, NIQL ABI 2.7 (1.0.0-rc8.32): the oldest helper that loads.
    lib = bind_native(
        path, {**_SIGNATURES, **_PATH_SIGNATURES, **_TOPOLOGY_SIGNATURES}, "niql_remote_"
    )
    _check_struct_sizes(path, _REMOTE_STRUCTS)
    return lib


def _check_struct_sizes(path: str, structs: tuple) -> None:
    """Refuse a helper that lays out one of these mirrored structs otherwise.

    Raises:
        OSError: The helper does not export ``niql_struct_size``, or one of
            ``structs`` (NIQL's name, its mirror) differs in size.
    """
    size_of = bind_native(
        path, {"niql_struct_size": (ctypes.c_size_t, [ctypes.c_char_p], False)}, "niql_"
    ).struct_size
    for name, mirror in structs:
        size = size_of(name.encode())
        if size != ctypes.sizeof(mirror):
            raise OSError(
                errno.EPROTO, f"{path}: NIQL's {name} is {size} bytes, not {ctypes.sizeof(mirror)}"
            )


# The topology (NIQL ABI 1.4).
class _Gid(ctypes.Structure):
    _fields_ = [
        ("index", ctypes.c_int32),
        ("type", ctypes.c_int32),
        ("gid", ctypes.c_uint8 * 16),
        ("netdev", ctypes.c_char * 32),
        ("master", ctypes.c_char * 32),
    ]


class _Card(ctypes.Structure):
    _fields_ = [
        ("device", ctypes.c_char * 64),
        ("pci", ctypes.c_char * 32),
        ("port", ctypes.c_int32),
        ("active", ctypes.c_int32),
        ("link_layer", ctypes.c_int32),
        ("rate_gbps", ctypes.c_int32),
        ("numa", ctypes.c_int32),
        ("gpu", ctypes.c_int32),
        ("dist", ctypes.c_int32),
        ("fabric", ctypes.c_int32),
        ("tier", ctypes.c_int32),
        ("why", ctypes.c_int32),
        ("gid_index", ctypes.c_int32),
        ("ngids", ctypes.c_int32),
        ("gids", _Gid * 8),
        ("flags", ctypes.c_uint32),
        ("netdevs", ctypes.c_char * 64),
        # NIQL_REMOTE_RULE_STORAGE only, empty otherwise.
        ("reason", ctypes.c_char * 160),
        ("owners", ctypes.c_char * 96),
    ]


# NIQL_REMOTE_CF_*: a card's fabric evidence, its never rules, and an operator's list.
_SIGNALS = (
    (0x01, "ib"),
    (0x02, "vrf"),
    (0x04, "job-listed"),
    (0x08, "paired"),
    (0x10, "default-route"),
    (0x20, "storage"),
    (0x40, "lnet"),
    (0x80, "listed"),
)


class _Gpu(ctypes.Structure):
    _fields_ = [
        ("pci", ctypes.c_char * 32),
        ("numa", ctypes.c_int32),
        ("card", ctypes.c_int32),
        ("dist", ctypes.c_int32),
    ]


class _TopologyOptions(ctypes.Structure):
    """``niql_remote_topo_opts`` (niql_remote.h)."""

    _fields_ = [
        ("size", ctypes.c_uint32),
        ("cpu", ctypes.c_int32),
        ("numa", ctypes.c_int32),
        ("gpu_pci", ctypes.c_char_p),
        ("local_ip", ctypes.c_char_p),
        ("devices", ctypes.c_char_p),
        ("sys_root", ctypes.c_char_p),
        ("job_devices", ctypes.c_char_p),
        ("rule", ctypes.c_uint32),  # 0: the library's default
        ("pin", ctypes.c_uint32),  # 0: the pin's default, auto
    ]


class _Topology(ctypes.Structure):
    """``niql_remote_topo`` (niql_remote.h)."""

    _fields_ = [
        ("size", ctypes.c_uint32),
        ("numa", ctypes.c_int32),
        ("gpu", ctypes.c_int32),
        ("choice", ctypes.c_int32),
        ("why", ctypes.c_int32),
        ("ngpus", ctypes.c_int32),
        ("ncards", ctypes.c_int32),
        ("truncated", ctypes.c_int32),
        ("gpus", _Gpu * 16),
        ("cards", _Card * 256),  # NIQL_REMOTE_TOPO_CARDS
        ("rule", ctypes.c_uint32),
        ("rdma_fs", ctypes.c_uint32),
        ("unattributed", ctypes.c_uint32),
        ("res", ctypes.c_int32),
        ("unclassified", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
        ("inconclusive", ctypes.c_char * 160),
        ("why_text", ctypes.c_char * 192),
    ]


# The mirrored structs that _load's calls take, by NIQL's names.
_REMOTE_STRUCTS = (
    ("niql_remote_domain_opts", _DomainOptions),
    ("niql_remote_info", _Info),
    ("niql_remote_stats", _Stats),
    ("niql_remote_topo_opts", _TopologyOptions),
    ("niql_remote_topo", _Topology),
    ("niql_remote_egress", _Egress),
)


_TOPOLOGY_SIGNATURES = {
    # name: (restype, argtypes, releases the GIL): sysfs reads at setup only.
    "niql_remote_topology": (
        ctypes.c_int32,
        [ctypes.POINTER(_TopologyOptions), ctypes.POINTER(_Topology)],
        True,
    ),
    "niql_remote_topology_describe": (
        ctypes.c_int32,
        [ctypes.POINTER(_Topology), ctypes.c_char_p, ctypes.c_size_t],
        False,
    ),
    "niql_remote_dist_name": (ctypes.c_char_p, [ctypes.c_int32], False),
    "niql_remote_why_name": (ctypes.c_char_p, [ctypes.c_int32], False),
}


@dataclass(frozen=True)
class Card:
    """One RDMA port of this host, as :func:`topology` sees it for one caller.

    ``tier`` is 1 for the caller's GPU's card (behind a shared PCIe switch, or
    an operator's list), 2 for another fabric card on its NUMA node, 0 for
    neither, with ``why`` saying why: ``default-route``, ``storage`` or
    ``lnet`` (never used), ``names-full`` (more network device names than
    NIQL can check against those rules), ``not-listed``, ``not-job-listed``,
    ``not-fabric``, ``other-socket``, ``no-address`` or ``down``. ``fabric``
    is true for a card with fabric evidence and no never rule, on either
    socket.
    ``address`` is the GID the card's endpoint uses (an IPv4 address on RoCE,
    the GID itself on InfiniBand), with that GID's ``netdev`` and its ``vrf``;
    ``netdevs`` are all of the card's netdevs and ``signals`` its evidence and
    never rules (``ib``, ``vrf``, ``job-listed``, ``paired``, ``default-route``,
    ``storage``, ``lnet``, ``listed``).
    """

    device: str
    port: int
    pci: str
    link: str
    rate_gbps: int
    numa: int
    fabric: bool
    dist: str
    tier: int
    why: str
    address: str | None
    netdev: str
    vrf: str
    netdevs: tuple[str, ...] = ()
    signals: tuple[str, ...] = ()


@dataclass(frozen=True)
class Topology:
    """:func:`topology`'s result: every card, the choice (or ``None`` and ``why``) and ``line``."""

    numa: int
    gpu: str | None
    cards: tuple[Card, ...]
    choice: Card | None
    why: str
    line: str


def _gid_address(gid: _Gid) -> str:
    raw = bytes(gid.gid)
    if raw[:12] == b"\0" * 10 + b"\xff\xff":
        return str(ipaddress.IPv4Address(raw[12:]))
    return str(ipaddress.IPv6Address(raw))


def topology(
    gpu_pci: str | None = None,
    *,
    numa: int = -1,
    local_ip: str | None = None,
    devices: str | None = None,
    sys_root: str | None = None,
    job_devices: str | None = None,
) -> Topology:
    """This host's RDMA cards and the one a receiver for ``gpu_pci`` takes (NIQL's rule).

    Args:
        gpu_pci: The caller's GPU as a PCI address (:func:`gpu_pci_address`),
            ``None`` if unknown (then only its NUMA node counts).
        numa: The caller's NUMA node; ``-1`` takes the calling thread's or
            the GPU's.
        local_ip: An IPv4 address to prefer, such as an address-map entry:
            every RoCE card that has its GID uses that GID.
        devices: Comma-separated device names that replace the rule (never a
            card a never rule excludes).
        sys_root: A root for the ``/sys`` and ``/proc`` reads (tests).
        job_devices: The job's device list in ``NCCL_IB_HCA``'s syntax;
            ``None`` reads the environment (``NCCL_IB_HCA``, else
            ``UCX_NET_DEVICES`` when it names an RDMA device), ``""`` none.

    Raises:
        OSError: The helper cannot be loaded (:func:`remote_library`), or the
            topology cannot be read.
    """
    lib = remote_library()
    out = _Topology(size=ctypes.sizeof(_Topology))
    options = _TopologyOptions(
        size=ctypes.sizeof(_TopologyOptions),
        cpu=-1,
        numa=numa,
        gpu_pci=None if gpu_pci is None else gpu_pci.encode(),
        local_ip=None if local_ip is None else local_ip.encode(),
        devices=None if devices is None else devices.encode(),
        sys_root=None if sys_root is None else sys_root.encode(),
        job_devices=None if job_devices is None else job_devices.encode(),
    )
    _check(lib.topology(ctypes.byref(options), ctypes.byref(out)), "niql_remote_topology")
    need = lib.topology_describe(ctypes.byref(out), None, 0)
    text = ctypes.create_string_buffer(max(need, 0) + 1)
    lib.topology_describe(ctypes.byref(out), text, len(text))
    cards = []
    for index in range(out.ncards):
        c = out.cards[index]
        gid = next((g for g in c.gids[: c.ngids] if g.index == c.gid_index), None)
        cards.append(
            Card(
                device=c.device.decode(),
                port=c.port,
                pci=c.pci.decode(),
                link={1: "ib", 2: "roce"}.get(c.link_layer, "unknown"),
                rate_gbps=c.rate_gbps,
                numa=c.numa,
                fabric=bool(c.fabric),
                dist=lib.dist_name(c.dist).decode(),
                tier=c.tier,
                why=lib.why_name(c.why).decode(),
                address=None if gid is None else _gid_address(gid),
                netdev="" if gid is None else gid.netdev.decode(),
                vrf="" if gid is None else gid.master.decode(),
                netdevs=tuple(n for n in c.netdevs.decode().split(",") if n),
                signals=tuple(name for bit, name in _SIGNALS if c.flags & bit),
            )
        )
    return Topology(
        numa=out.numa,
        gpu=out.gpus[out.gpu].pci.decode() if out.gpu >= 0 else None,
        cards=tuple(cards),
        choice=cards[out.choice] if out.choice >= 0 else None,
        why=lib.why_name(out.why).decode() if out.choice < 0 else "ok",
        line=text.value.decode(),
    )


def card_address(card: Card, addresses: dict[str, str] | None = None) -> str | None:
    """The IPv4 address a socket on ``card`` uses, or ``None`` if it has none.

    On RoCE, the address of the GID the card's endpoint uses (``card.address``:
    :func:`topology`'s ``local_ip`` when the card holds it, else its first IPv4
    GID). On InfiniBand, whose GIDs are not IP addresses, the IPv4 address of
    the first of its network devices by name that has one: its IPoIB interface.

    Args:
        card: A card from :func:`topology`.
        addresses: Each interface's first IPv4 address; ``None`` reads them.
    """
    if card.address is not None:
        try:
            return str(ipaddress.IPv4Address(card.address))
        except ValueError:
            pass  # an InfiniBand GID, or a RoCE card with IPv6 GIDs only
    if addresses is None:
        addresses = _interface_addresses()
    return next((addresses[name] for name in sorted(card.netdevs) if name in addresses), None)


def card_holding(
    found: Topology, address: str, addresses: dict[str, str] | None = None
) -> Card | None:
    """The card of ``found`` (a :func:`topology`) that holds the IPv4 ``address``, or ``None``.

    A RoCE card holds it when it has the address's GID: a topology read with
    ``local_ip=address`` gives every such card that address. Any card holds it
    when one of its network devices has it as its first IPv4 address: an
    IPoIB interface's first address, the one NIQL describes the card with. A
    later address of that interface is not one the card holds.

    Args:
        addresses: Each interface's first IPv4 address; ``None`` reads them.
    """
    for card in found.cards:
        if card.address == address:
            return card
    if addresses is None:
        addresses = _interface_addresses()
    held = {name for name, ip in addresses.items() if ip == address}
    return next((card for card in found.cards if held.intersection(card.netdevs)), None)


def gpu_pci_address(device: int) -> str | None:
    """CUDA device ``device``'s PCI address (``"0000:1b:00.0"``), or ``None`` if unknown."""
    try:
        import torch

        props = torch.cuda.get_device_properties(device)
        # torch's type stub lacks these PCI fields; its builds have them.
        # pyrefly: ignore [missing-attribute]
        return f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
    except Exception:  # noqa: BLE001 - no CUDA, no such device, or an older torch: unknown
        return None


# ------------------------------------------------------------- pair verdict and TCP pin
# NIQL describes an endpoint (niql_endpoint_describe) and chooses for a pair from both ends'
# descriptors (niql_pair_select, a pure function, so both ends reach the same verdict from the same
# bytes); since NIQL ABI 1.11 the descriptor carries the card's socket facts and the choice the TCP
# pin's verdict. A TCP endpoint bound only to its card's address leaves by whatever port the main
# table's first route names, which on a host with two ports in one subnet (two planes of a rail) can
# be the other port; the pin binds it to the card's netdev as well (Channel's bind_device). The
# verdict also says whether RDMA and TCP are both safe for the pair, so the two can be measured,
# and since NIQL ABI 1.13 how far apart the measure's probes go.
_CPU_WORDS = 16  # NIQL_PAIR_CPU_WORDS
_PAIR_REQ_AUTO = 0  # NIQL_PAIR_REQ_AUTO: the verdict weighs RDMA and TCP alike
_PIN_ENDS = ("both ends", "the source", "the destination")  # niql_pair_choice.tcp_pin_end


class _PairCard(ctypes.Structure):
    """``niql_pair_card`` (niql_remote.h): the card an endpoint's GPU would use."""

    _fields_ = [
        ("device", ctypes.c_char * 64),
        ("netdev", ctypes.c_char * 32),
        ("ipv4", ctypes.c_char * 16),
        ("vrf", ctypes.c_char * 32),
        ("port", ctypes.c_int32),
        ("tier", ctypes.c_int32),
        ("why", ctypes.c_int32),
        ("link_layer", ctypes.c_int32),
        ("rule", ctypes.c_uint32),
        ("screen", ctypes.c_uint32),
        ("nvectors", ctypes.c_int32),
        ("affine", ctypes.c_int32),
        ("tie_break", ctypes.c_int32),
        ("park_cpu_plus1", ctypes.c_int32),
        ("vector_cpus", ctypes.c_uint64 * _CPU_WORDS),
    ]


class _PairPin(ctypes.Structure):
    """``niql_pair_pin`` (niql_remote.h, ABI 1.11): the card's socket facts for the TCP pin."""

    _fields_ = [
        ("wanted", ctypes.c_uint32),
        ("bind_ok", ctypes.c_int32),
        ("holders", ctypes.c_int32),
        ("prefix_len", ctypes.c_int32),
        ("route_first", ctypes.c_int32),
        ("rp_filter", ctypes.c_int32),
        ("arp_ok", ctypes.c_int32),
        ("reserved", ctypes.c_uint32),
        ("route_dev", ctypes.c_char * 32),
        ("arp_dev", ctypes.c_char * 32),
    ]


class _EndpointDesc(ctypes.Structure):
    """``niql_endpoint_desc`` (niql_remote.h): one endpoint as it describes itself."""

    _fields_ = [
        ("size", ctypes.c_uint32),
        ("caps", ctypes.c_uint32),
        ("node_id", ctypes.c_uint8 * 32),
        ("pid", ctypes.c_uint64),
        ("start_time", ctypes.c_uint64),
        ("allowed_cpus", ctypes.c_uint64 * _CPU_WORDS),
        ("packages", ctypes.c_uint64),
        ("numa", ctypes.c_uint64),
        ("core", ctypes.c_int32),
        ("cpu_now", ctypes.c_int32),
        ("node_now", ctypes.c_int32),
        ("idle_residency_us", ctypes.c_uint32),
        ("idle_exit_us", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("host", ctypes.c_char * 64),
        ("gpu_pci", ctypes.c_char * 32),
        ("rack_id", ctypes.c_uint8 * 16),
        ("card", _PairCard),
        # ABI 1.11 (appended): the card's socket facts for the TCP pin.
        ("pin", _PairPin),
    ]


class _SlicePolicy(ctypes.Structure):
    """``niql_slice_policy`` (niql.h)."""

    _fields_ = [
        (name, ctypes.c_uint32)
        for name in (
            "size derived residency_us exit_us linger_cap_ms linger_count step_slice_ms reserved"
        ).split()
    ]


class _Measure(ctypes.Structure):
    """``niql_remote_measure`` (niql_remote.h)."""

    _fields_ = [
        (name, ctypes.c_int32 if name not in ("size", "rounds", "leg") else ctypes.c_uint32)
        for name in "size status choice why transport failed rounds leg".split()
    ] + [
        (name, ctypes.c_uint64)
        for name in "ep_ns fd_ns ep_min_ns ep_max_ns fd_min_ns fd_max_ns elapsed_ns".split()
    ]


class _MeasureOptions(ctypes.Structure):
    """``niql_remote_measure_opts`` (niql_remote.h): rounds and gap 0 take NIQL's defaults."""

    _fields_ = [
        ("size", ctypes.c_uint32),
        ("rounds", ctypes.c_uint32),
        ("gap_ns", ctypes.c_uint64),
        ("deadline_ns", ctypes.c_uint64),
    ]


class _PairOptions(ctypes.Structure):
    """``niql_pair_opts`` (niql_remote.h)."""

    _fields_ = [
        ("size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("tier", ctypes.c_int32),
        ("request", ctypes.c_uint32),
    ]


class _PairChoice(ctypes.Structure):
    """``niql_pair_choice`` (niql_remote.h): a pair's choice, its TCP pin and its measure gap."""

    _fields_ = [
        ("size", ctypes.c_uint32),
        ("tier", ctypes.c_int32),
        ("transport", ctypes.c_int32),
        ("fallback", ctypes.c_int32),
        ("candidates", ctypes.c_uint32),
        ("measure", ctypes.c_int32),
        ("settled", ctypes.c_int32),
        ("park_cpu", ctypes.c_int32),
        ("mem_node", ctypes.c_int32),
        ("same_rack", ctypes.c_int32),
        ("slices", _SlicePolicy),
        ("measured", _Measure),
        ("src_host", ctypes.c_char * 64),
        ("dst_host", ctypes.c_char * 64),
        ("src_card", _PairCard),
        ("dst_card", _PairCard),
        ("excluded", ctypes.c_char * 256),
        ("reason", ctypes.c_char * 192),
        ("tcp_pin", ctypes.c_int32),
        ("tcp_pin_why", ctypes.c_int32),
        ("tcp_pin_end", ctypes.c_int32),
        ("tcp_off_card", ctypes.c_int32),
        ("src_bind", ctypes.c_char * 32),
        ("dst_bind", ctypes.c_char * 32),
        ("tcp_pin_note", ctypes.c_char * 192),
        # ABI 1.13 (appended): the measure's probe gap for the pair.
        ("measure_gap_ns", ctypes.c_uint64),
    ]


_PAIR_SIGNATURES = {
    # name: (restype, argtypes, releases the GIL): describe reads sysfs and /proc at setup; the
    # others are pure, or one setsockopt.
    "niql_endpoint_describe": (
        ctypes.c_int32,
        [ctypes.POINTER(_TopologyOptions), ctypes.c_void_p, ctypes.POINTER(_EndpointDesc)],
        True,
    ),
    "niql_pair_select": (
        ctypes.c_int32,
        [
            ctypes.POINTER(_EndpointDesc),
            ctypes.POINTER(_EndpointDesc),
            ctypes.POINTER(_PairOptions),
            ctypes.POINTER(_PairChoice),
        ],
        False,
    ),
    "niql_pair_describe": (
        ctypes.c_int32,
        [ctypes.POINTER(_PairChoice), ctypes.c_char_p, ctypes.c_size_t],
        False,
    ),
    "niql_pair_pin_why_name": (ctypes.c_char_p, [ctypes.c_int32], False),
    "niql_struct_size": (ctypes.c_size_t, [ctypes.c_char_p], False),
}
# The mirrored structs, by NIQL's names: a helper that lays one out otherwise serves no pin.
_PAIR_STRUCTS = (
    ("niql_endpoint_desc", _EndpointDesc),
    ("niql_pair_choice", _PairChoice),
    ("niql_pair_opts", _PairOptions),
    ("niql_pair_pin", _PairPin),
    ("niql_remote_topo_opts", _TopologyOptions),
)


@functools.cache
def _load_pair(path: str) -> types.SimpleNamespace:
    lib = bind_native(path, _PAIR_SIGNATURES, "niql_")
    _check_struct_sizes(path, _PAIR_STRUCTS)
    return lib


def pair_library() -> types.SimpleNamespace:
    """Load the pair verdict, the pin and the measure's gap (NIQL ABI 1.13) from the helper.

    Raises:
        OSError: The helper cannot be loaded, predates NIQL ABI 1.13, or lays a
            struct out otherwise.
    """
    return _load_pair(os.environ.get(_LIBRARY_ENV) or _TH_COMMON_LIBRARY)


def _desc_from(data: bytes) -> _EndpointDesc:
    """A descriptor's bytes, as a peer sent them, as NIQL's struct.

    A reader takes its own fields of a longer descriptor (one with fields
    appended); a shorter one is refused, as NIQL refuses it.

    Raises:
        ValueError: The bytes, or the size they declare, are shorter than a
            descriptor.
    """
    desc = _EndpointDesc()
    if len(data) < ctypes.sizeof(desc):
        raise ValueError(f"An endpoint descriptor of {len(data)} bytes is too short")
    ctypes.memmove(ctypes.addressof(desc), data, ctypes.sizeof(desc))
    if desc.size < ctypes.sizeof(desc):
        raise ValueError(f"An endpoint descriptor declares {desc.size} bytes")
    desc.size = ctypes.sizeof(desc)
    return desc


@dataclass(frozen=True)
class Endpoint:
    """One end of a pair as NIQL describes it (``niql_endpoint_describe``).

    ``data`` is the descriptor itself: the bytes that cross the bootstrap. They
    hold no secret. The other fields are read from it: the short ``host`` name,
    the card's ``device`` and ``port``, the ``netdev`` that holds the card's IPv4
    ``address`` (``""`` none) and that netdev's ``vrf`` (``""`` none).
    """

    data: bytes
    host: str
    device: str
    port: int
    netdev: str
    address: str
    vrf: str

    @classmethod
    def from_bytes(cls, data: bytes) -> "Endpoint":
        """Read a descriptor's bytes.

        Raises:
            ValueError: They are not a descriptor (:func:`_desc_from`).
        """
        desc = _desc_from(data)
        return cls(
            data=bytes(data),
            host=desc.host.decode(errors="replace"),
            device=desc.card.device.decode(errors="replace"),
            port=desc.card.port,
            netdev=desc.card.netdev.decode(errors="replace"),
            address=desc.card.ipv4.decode(errors="replace"),
            vrf=desc.card.vrf.decode(errors="replace"),
        )


def describe(
    gpu_pci: str | None,
    device: str,
    *,
    port: int | None = None,
    local_ip: str | None = None,
    sys_root: str | None = None,
) -> Endpoint:
    """This thread's endpoint on the card ``device``'s ``port`` (``niql_endpoint_describe``).

    The device list holds that card alone (NIQL's ``device:port`` entry), so
    the descriptor's card is the card whose address the caller's TCP channel
    uses, whatever NIQL's own pick for the GPU would be. Its pin facts are that
    card's netdev's, read without privilege, with the pin asked for (NIQL's
    default), which NIQL's verdict for the pair reads from both ends'
    descriptors.

    Args:
        gpu_pci: The caller's GPU (:func:`gpu_pci_address`), ``None`` if unknown.
        device: The card's RDMA device name.
        port: The card's port; ``None`` lists every port of ``device``, of
            which NIQL describes the first that ranks highest.
        local_ip: The address the caller's channel uses, which picks the card's
            GID where it holds several (a RoCE card); ``None``: NIQL's pick.
        sys_root: A root for the ``/sys`` and ``/proc`` reads (tests).

    Raises:
        OSError: The helper has no pair verdict (:func:`pair_library`), or the
            call failed.
    """
    lib = pair_library()
    options = _TopologyOptions(
        size=ctypes.sizeof(_TopologyOptions),
        cpu=-1,
        numa=-1,
        gpu_pci=None if gpu_pci is None else gpu_pci.encode(),
        local_ip=None if local_ip is None else local_ip.encode(),
        devices=(device if port is None else f"{device}:{port}").encode(),
        sys_root=None if sys_root is None else sys_root.encode(),
    )
    out = _EndpointDesc(size=ctypes.sizeof(_EndpointDesc))
    _check(
        lib.endpoint_describe(ctypes.byref(options), None, ctypes.byref(out)),
        "niql_endpoint_describe",
    )
    return Endpoint.from_bytes(ctypes.string_at(ctypes.addressof(out), ctypes.sizeof(out)))


@dataclass(frozen=True)
class PairChoice:
    """NIQL's choice for a TCP pair (:func:`pair_choice`), as far as its channels need it.

    ``measure`` is true when RDMA and TCP are both safe for the pair, so a
    measure may decide between them. ``pin`` is 1 when both ends pin their
    TCP endpoints: the source to ``src_bind``, the destination to
    ``dst_bind`` (``""`` for a card in a VRF, which the VRF pins already). It
    is 0 when the pin is off (an end did not ask for it, or TCP on the two
    cards is no candidate) and -1 when a gate at an end declined it. ``why``
    names the reason (NIQL's words) and ``end`` the end it concerns.
    ``off_card``: unpinned, and an end's TCP leaves by another port than its
    card's. ``note`` is the verdict in words and ``line`` the pair's one log
    line (``niql_pair_describe``). ``measure_gap_ns`` is, where ``measure``,
    how far apart the measure's probes go: NIQL's twice the destination's
    deepest idle-state residency, so its CPUs idle before each probe as deeply
    as between real wakes; 0 otherwise.
    """

    measure: bool
    pin: int
    why: str
    end: str
    off_card: bool
    src_bind: str
    dst_bind: str
    note: str
    line: str
    measure_gap_ns: int


def pair_choice(source: Endpoint, destination: Endpoint) -> PairChoice:
    """NIQL's choice for the pair from ``source`` to ``destination``, which waits (``niql_pair_select``).

    A pure function of the two descriptors: both ends reach the same verdict
    from the same bytes. The request is auto, so the verdict weighs both
    transports: whether RDMA and TCP are both safe for the pair
    (``measure``; a TCP request leaves RDMA out, and with it the measure),
    and TCP's pin, which NIQL decides wherever TCP is a candidate.

    Raises:
        OSError: The helper has no pair verdict, or the call failed.
        ValueError: A descriptor is malformed.
    """
    lib = pair_library()
    src, dst = _desc_from(source.data), _desc_from(destination.data)
    options = _PairOptions(size=ctypes.sizeof(_PairOptions), tier=-1, request=_PAIR_REQ_AUTO)
    out = _PairChoice(size=ctypes.sizeof(_PairChoice))
    result = lib.pair_select(
        ctypes.byref(src), ctypes.byref(dst), ctypes.byref(options), ctypes.byref(out)
    )
    _check(result, "niql_pair_select")
    need = lib.pair_describe(ctypes.byref(out), None, 0)
    text = ctypes.create_string_buffer(max(need, 0) + 1)
    lib.pair_describe(ctypes.byref(out), text, len(text))
    return PairChoice(
        measure=bool(out.measure),
        pin=out.tcp_pin,
        why=lib.pair_pin_why_name(out.tcp_pin_why).decode(),
        end=_PIN_ENDS[out.tcp_pin_end] if 0 <= out.tcp_pin_end < len(_PIN_ENDS) else "?",
        off_card=bool(out.tcp_off_card),
        src_bind=out.src_bind.decode(),
        dst_bind=out.dst_bind.decode(),
        note=out.tcp_pin_note.decode(),
        line=text.value.decode(),
        measure_gap_ns=out.measure_gap_ns,
    )


@dataclass(frozen=True)
class Measured:
    """One pair's measure: which of its RDMA queue pair and its TCP endpoint wakes the follower sooner.

    ``choice`` is ``"rdma"`` or ``"tcp"``, or ``None`` when the pair has no
    verdict, and ``status`` (0, or the pair's ``-errno``) says why. ``why`` is
    ``"faster"``, ``"tie"`` (within the tie band, which RDMA keeps) or
    ``"failed"``. ``rdma_ns`` and ``tcp_ns`` are the two medians of the wake
    round trips, and ``line`` is NIQL's own line for logs.
    """

    choice: str | None
    why: str
    status: int
    rdma_ns: int
    tcp_ns: int
    line: str


def remote_library() -> types.SimpleNamespace:
    """Load NIQL's ``niql_remote`` from ``TLLM_REMOTE_WAKE_LIBRARY`` or TensorRT-LLM's ``libth_common.so``.

    Every function this module binds is needed, so the library must be NIQL
    ABI 2.7 (1.0.0-rc8.32) or newer, the first with the TCP route query by
    source address (``niql_remote_egress_route_from``).

    Raises:
        OSError: The library cannot be loaded, it lacks one of the functions
            this module binds (as a library older than NIQL ABI 2.7 does),
            which the error names, or it lays out a mirrored struct otherwise.
    """
    return _load(os.environ.get(_LIBRARY_ENV) or _TH_COMMON_LIBRARY)


def _deadline_ns(deadline: float) -> int:
    """A ``time.monotonic()`` deadline as NIQL's absolute ``CLOCK_MONOTONIC`` nanoseconds.

    On Linux ``time.monotonic()`` reads that clock, so the deadline converts by
    itself: no second clock read, whose delay would move it. A passed deadline
    stays in the past (1 at the least), never NIQL's no-wait 0.
    """
    return max(int(deadline * 1e9), 1)


def _check(result: int, what: str) -> None:
    if result < 0:
        raise OSError(-result, f"{what}: {os.strerror(-result)}")


class RdmaUnavailable(OSError):
    """VERBS cannot serve this rank; ``reason`` is NIQL's name for why (e.g. ``not-numa``)."""

    def __init__(self, reason: str) -> None:
        super().__init__(errno.ENODEV, f"RDMA unavailable: {reason}")
        self.reason = reason


class _Domain:
    """A ``niql_remote`` domain. Its channels keep it open; it closes when the last one does."""

    def __init__(self, lib: types.SimpleNamespace) -> None:
        self._lib = lib
        self._handle = ctypes.c_void_p()
        self._channels = 0

    def close(self) -> None:
        """Close the domain; its channels must be closed first."""
        if self._handle.value is not None:
            self._lib.domain_close(self._handle)
            self._handle = ctypes.c_void_p()

    def release(self) -> None:
        """Close the domain if none of its channels is open: one whose channel failed to open."""
        if self._channels == 0:
            self.close()


class RdmaDomain(_Domain):
    """A ``niql_remote`` domain on this host's RDMA device, VERBS only.

    Args:
        local_ip: An IPv4 address of this rank, whose GID a RoCE card uses
            when it has it (and which picks the RoCE device without
            ``device`` or ``fabric``); ``None`` takes the first RoCE v2 IPv4 GID.
        receiver: Whether its channels receive. A receiver uses VERBS only with
            a completion vector whose interrupt targets a CPU in its thread's
            affinity, on the device's NUMA node; its thread sleeps pinned to
            that CPU and gets its affinity back when it wakes (a thread whose
            affinity no longer holds that CPU sleeps where it is).
        device: The RDMA device to open, such as ``mlx5_0``; ``None`` takes the
            first one by name with an active port, preferring a receiver's
            NUMA node. An InfiniBand port needs no address; a RoCE port needs
            a v2 GID for ``local_ip``.
        port: With ``device``, the port to open: a card's (:class:`Card`), since
            each port of a device is its own card, with its own never rules.
            ``None`` takes the device's first active port.
        fabric: With no ``device``, take NIQL's fabric card (:func:`topology`)
            for ``gpu_pci`` instead: never a storage, front-end or management
            card. With no fabric card for this rank, a receiver gets
            ``RdmaUnavailable`` with reason ``not-fabric``.
        gpu_pci: The rank's GPU, for ``fabric``.
        devices: For ``fabric``, comma-separated device names that replace the rule.
        verbs_lib: The libibverbs to load; ``None`` loads ``libibverbs.so.1``.
        sys_root: A root for the sysfs and procfs reads; ``None`` reads the
            host's.

    Raises:
        RdmaUnavailable: VERBS cannot serve this rank (``reason`` NIQL's, or
            ``unavailable`` where NIQL names none), or the helper cannot be
            loaded (``reason`` ``no-helper``).
        OSError: The domain cannot be opened.
    """

    def __init__(
        self,
        local_ip: str | None,
        *,
        receiver: bool,
        device: str | None = None,
        port: int | None = None,
        fabric: bool = False,
        gpu_pci: str | None = None,
        devices: str | None = None,
        verbs_lib: str | None = None,
        sys_root: str | None = None,
    ) -> None:
        if port is not None and (device is None or port < 1):
            raise ValueError(f"an RDMA port needs its device and a number from 1 ({port!r})")
        try:
            super().__init__(remote_library())
        except OSError as error:
            raise RdmaUnavailable("no-helper") from error
        fabric = fabric and device is None
        flags = _F_AFFINE_ONLY | _F_NUMA_ONLY | (_F_PARK_ON_IRQ_CPU if receiver else 0)
        flags |= _F_FABRIC if fabric else 0
        options = _DomainOptions(
            size=ctypes.sizeof(_DomainOptions),
            transports=_VERBS,
            flags=flags,
            flags_set=1,
            cpu=-1,
            comp_vector=-1,
            device=None if device is None else device.encode(),
            port=0 if port is None else port,
            gid_index=-1,
            local_ip=None if local_ip is None else local_ip.encode(),
            max_msg=_MAX_MESSAGE,
            rnr_retry=-1,
            ack_timeout=-1,
            retry_cnt=-1,
            verbs_lib=None if verbs_lib is None else verbs_lib.encode(),
            sys_root=None if sys_root is None else sys_root.encode(),
            gpu_pci=None if gpu_pci is None or not fabric else gpu_pci.encode(),
            devices=None if devices is None or not fabric else devices.encode(),
        )
        result = self._lib.domain_open(ctypes.byref(options), ctypes.byref(self._handle))
        if result == -errno.ENOTSUP:
            # No transport left: open once more with TCP allowed, only to read why.
            options.transports = _VERBS | _TCP
            probe = ctypes.c_void_p()
            reason = "unavailable"
            if self._lib.domain_open(ctypes.byref(options), ctypes.byref(probe)) == 0:
                found = self._reason(probe)
                self._lib.domain_close(probe)
                # VERBS opens this time, so NIQL has no name for the first open's failure.
                if found != "ok":
                    reason = found
            raise RdmaUnavailable(reason)
        _check(result, "niql_remote_domain_open")
        reason = self._reason(self._handle)
        if receiver and reason != "ok":
            self.close()
            raise RdmaUnavailable(reason)

    def _reason(self, handle: ctypes.c_void_p) -> str:
        info = _Info(size=ctypes.sizeof(_Info))
        self._lib.domain_info(handle, ctypes.byref(info))
        return self._lib.reason_name(info.verbs_reason).decode()


class TcpDomain(_Domain):
    """A ``niql_remote`` domain for TCP endpoints on ``address``, an IPv4 address of this host.

    A follower's receiving channel listens on it, and the leader's sending
    channel connects from it; ``None`` (a sending channel only) leaves the
    source to the main routing table. NIQL binds an address that only a VRF
    holds inside that VRF.

    Raises:
        OSError: The helper cannot be loaded, or the domain cannot be opened.
    """

    def __init__(self, address: str | None) -> None:
        super().__init__(remote_library())
        options = _DomainOptions(
            size=ctypes.sizeof(_DomainOptions),
            transports=_TCP,
            cpu=-1,
            comp_vector=-1,
            gid_index=-1,
            local_ip=None if address is None else address.encode(),
            max_msg=_MAX_MESSAGE,
            rnr_retry=-1,
            ack_timeout=-1,
            retry_cnt=-1,
        )
        _check(
            self._lib.domain_open(ctypes.byref(options), ctypes.byref(self._handle)),
            "niql_remote_domain_open",
        )


class Channel:
    """One NIQL endpoint to one peer: an RDMA queue pair or a TCP connection, by its domain.

    Args:
        domain: The domain to open it in (:class:`RdmaDomain` or
            :class:`TcpDomain`); the channel keeps it open.
        receive: A follower's receiving channel, or the leader's sending one.
        bind_device: For a TCP channel, the pin: the network device its
            sockets bind to, as well as the domain's address (NIQL's verdict's
            ``src_bind`` at the leader, ``dst_bind`` at the follower, when the
            pair pins). A pinned path that fails at setup leaves the pair
            connected unpinned (:meth:`info`'s ``tcp_pin``). ``None`` or ``""``:
            no device to bind.
        pinned: Whether NIQL's verdict pins the pair (its ``tcp_pin`` is 1),
            which both ends pass (``NIQL_REMOTE_EP_PIN``). An end in a VRF has
            no device to bind, since its sockets bind the VRF, whose table
            routes them; it still takes part in the pin: it offers its listener
            as the pinned one, and it dials the peer's pinned listener first.
        strict: For a dialing end of a pinned pair, that its connect fails
            rather than fall back to the plain path when the pinned connection
            fails (``NIQL_REMOTE_EP_PIN_STRICT``): for a pair whose plain path
            a screen refused.
        wake: A wake-only endpoint: its frames are hints, and a plain close at
            either end, in either order, is enough (a hint in flight may be
            lost). Both ends of a pair must be wake-only.

    Raises:
        OSError: The endpoint cannot be opened.
    """

    def __init__(
        self,
        domain: _Domain,
        *,
        receive: bool,
        bind_device: str | None = None,
        pinned: bool = False,
        strict: bool = False,
        wake: bool = False,
    ) -> None:
        self._lib = domain._lib
        self._domain = domain
        self._ep = ctypes.c_void_p()
        # Allocated before NIQL opens the endpoint, which nothing would close if they failed.
        self._buffer = ctypes.create_string_buffer(_MAX_MESSAGE)
        self._length = ctypes.c_uint32()
        role = (_ROLE_RECV if receive else _ROLE_SEND) | (_ROLE_WAKE if wake else 0)
        options = None
        if bind_device or pinned or strict:
            options = ctypes.byref(
                _EndpointOptions(
                    size=ctypes.sizeof(_EndpointOptions),
                    flags=(_EP_PIN if pinned else 0) | (_EP_PIN_STRICT if strict else 0),
                    bind_device=bind_device.encode() if bind_device else None,
                )
            )
        _check(
            self._lib.open_ep(domain._handle, role, options, ctypes.byref(self._ep)),
            "niql_remote_open_ep",
        )
        domain._channels += 1

    def blob(self) -> bytes:
        """This end's connection blob, for the peer's ``connect``."""
        buffer = ctypes.create_string_buffer(_BLOB_BYTES)
        length = ctypes.c_size_t()
        result = self._lib.local_info(self._ep, buffer, len(buffer), ctypes.byref(length))
        if result == -errno.ENOSPC:
            buffer = ctypes.create_string_buffer(length.value)
            result = self._lib.local_info(self._ep, buffer, len(buffer), ctypes.byref(length))
        _check(result, "niql_remote_local_info")
        return buffer.raw[: length.value]

    def connect(self, peer: bytes, deadline: float) -> None:
        """Connect to the peer's blob (VERBS: the queue pair to RTR, then RTS; TCP: dial or admit)."""
        _check(
            self._lib.connect(self._ep, peer, len(peer), _deadline_ns(deadline)),
            "niql_remote_connect",
        )

    def send(self, data: bytes) -> None:
        """Send one message without waiting, holding the GIL; finish any rest with it released.

        One ``niql_remote_send_nowait`` (an inline post, or one ``MSG_DONTWAIT``
        send of the whole TCP frame) normally sends it, keeping the GIL as the
        node publish does: a call that releases it can wait a whole switch
        interval to take it back while another thread runs Python. A TCP frame
        the kernel took in part, or not at all, is finished by a send that can
        wait, with the GIL released, by a deadline (:func:`_finish_send`).

        Raises:
            OSError: The send failed (the endpoint failed, or an RDMA send
                queue was full), or a TCP frame was not sent whole by the
                deadline (``TimeoutError``).
        """
        _finish_send(self, data, self._lib.send_nowait(self._ep, data, len(data)))

    def send_nowait(self, data: bytes) -> bool:
        """Send one message only as far as the transport takes it now, holding the GIL; never waits.

        One ``niql_remote_send_nowait``, as :meth:`send` starts with, and nothing
        to finish it: a TCP frame the kernel took in part stays in the endpoint,
        which sends its rest before any later frame. One it took none of
        (``-EAGAIN``: no room, or an earlier frame's rest still pending), or one
        a full RDMA send queue refused, is not sent.

        Returns:
            Whether the transport took the message, whole or in part.

        Raises:
            OSError: The send failed (the endpoint failed).
        """
        result = self._lib.send_nowait(self._ep, data, len(data))
        if result == -errno.EAGAIN:
            return False
        _check(result, "niql_remote_send_nowait")
        return True

    def receive(self, deadline: float | None = None) -> bytes:
        """Wait for one message, by ``deadline`` (``time.monotonic()``) if given.

        The thread waits in the helper with the GIL released, and returns to
        Python after a signal so that its handlers run.

        Raises:
            TimeoutError: Nothing arrived by ``deadline``.
            OSError: The connection failed.
        """
        until = _FOREVER if deadline is None else _deadline_ns(deadline)
        while True:
            result = self._lib.recv(
                self._ep, self._buffer, _MAX_MESSAGE, ctypes.byref(self._length), until
            )
            if result == 0:
                return self._buffer.raw[: self._length.value]
            if result != -errno.EINTR:
                _check(result, "niql_remote_recv")

    def arm(self) -> bool:
        """Get ready to wait in the caller's poll set: whether a message is already here.

        When it is not, :meth:`wait_fd` becomes readable once one arrives;
        :meth:`receive_nowait` then takes it. Only for this receiver's own
        poll waits: it leaves a VERBS endpoint non-blocking.

        Raises:
            OSError: The endpoint failed (for example ``ECONNRESET``).
        """
        result = self._lib.arm(self._ep)
        _check(result, "niql_remote_arm")
        return result == 1

    def wait_fd(self) -> int:
        """The file descriptor that :meth:`arm` makes readable when a message arrives."""
        fd = self._lib.wait_fd(self._ep)
        if fd < 0:
            raise OSError(errno.ENOTCONN, "niql_remote_wait_fd: not connected")
        return fd

    def receive_nowait(self) -> bytes | None:
        """A message already delivered, or ``None``, without waiting.

        Raises:
            OSError: The connection failed.
        """
        result = self._lib.recv(self._ep, self._buffer, _MAX_MESSAGE, ctypes.byref(self._length), 0)
        if result == -errno.ETIMEDOUT:
            return None
        _check(result, "niql_remote_recv")
        return self._buffer.raw[: self._length.value]

    def flush(self, deadline: float) -> bool:
        """Wait until every earlier send has left this end, by ``deadline``.

        On RDMA, each send has reached the peer. On TCP, each frame has reached
        this host's kernel, which delivers it: the flush only finishes a frame
        the kernel took in part, and says nothing of the peer's receipt.

        Returns:
            Whether every send got that far: on RDMA, to the peer; on TCP, to
            the kernel. ``False`` on a timeout or failure.
        """
        return self._lib.flush(self._ep, _deadline_ns(deadline)) == 0

    def info(self) -> dict[str, object]:
        """Where this channel's wake lands, and a TCP channel's pin.

        The transport, device, vector, its IRQ's CPU and the park CPU (RDMA);
        ``tcp_pin`` (1 pinned, 0 not asked, -1 asked but on the plain path),
        its reason when a pin was asked (``tcp_pin_why``: NIQL's name, or its
        number when this helper's pair library is refused; else ``""``) and
        device (``tcp_dev``); a receiving TCP channel's listener ports
        (``tcp_port`` and ``tcp_pin_port``, 0 for none).
        """
        info = _Info(size=ctypes.sizeof(_Info))
        self._lib.info_get(self._ep, ctypes.byref(info))
        why = ""
        if info.tcp_pin:
            try:
                why = pair_library().pair_pin_why_name(info.tcp_pin_why).decode()
            except OSError:
                why = str(info.tcp_pin_why)
        return {
            "transport": self._lib.transport_name(info.transport).decode(),
            "device": info.device.decode(),
            "port": info.port,
            "link_layer": info.link_layer,
            "comp_vector": info.comp_vector,
            "irq": info.irq,
            "irq_cpu": info.irq_cpu,
            "park_cpu": info.park_cpu,
            "affine": bool(info.affine),
            "device_numa": info.device_numa,
            "cpu_numa": info.cpu_numa,
            "fabric_tier": info.fabric_tier,
            "tcp_pin": info.tcp_pin,
            "tcp_pin_why": why,
            "tcp_dev": info.tcp_dev.decode(),
            "tcp_port": info.tcp_port,
            "tcp_pin_port": info.tcp_pin_port,
        }

    def stats(self) -> dict[str, int]:
        """This channel's counters (NIQL's ``niql_remote_stats``)."""
        stats = _Stats(size=ctypes.sizeof(_Stats))
        self._lib.stats_get(self._ep, ctypes.byref(stats))
        return {name: getattr(stats, name) for name in _STATS}

    def close(self) -> None:
        """Close the endpoint, then the domain if it was its last channel."""
        if self._ep.value is None:
            return
        self._lib.close(self._ep)
        self._ep = ctypes.c_void_p()
        self._domain._channels -= 1
        if self._domain._channels == 0:
            self._domain.close()


def _finish_send(channel: Channel, data: bytes, result: int, deadline: float | None = None) -> None:
    """Finish a frame a nonblocking send left: ``result`` is that send's (``niql_remote_send_nowait``).

    0: sent. A TCP frame the kernel took none of (``-EAGAIN``: no room, or an
    earlier torn frame still pending) goes by ``niql_remote_send_by``, which
    finishes that earlier frame first. A frame left torn by either send (a
    result > 0) stays in the endpoint, and ``niql_remote_send_complete`` sends
    the rest before anything else. These calls can wait, with the GIL released,
    until one ``deadline`` (``time.monotonic()``; by default ``_FINISH_S`` from
    now). An RDMA queue's ``-EAGAIN`` stays an error: VERBS never waits, and
    ``niql_remote_send_by`` returns it again.

    Raises:
        TimeoutError: The frame was not sent whole by the deadline.
        OSError: The send failed.
    """
    if result <= 0 and result != -errno.EAGAIN:
        _check(result, "niql_remote_send_nowait")
        return
    until = _deadline_ns(time.monotonic() + _FINISH_S if deadline is None else deadline)
    if result < 0:
        result = channel._lib.send_by(channel._ep, data, len(data), until)
        if result <= 0:
            _check(result, "niql_remote_send_by")
            return
    # Torn: NIQL holds the rest, which goes before any other frame, by the same deadline.
    _check(channel._lib.send_complete(channel._ep, until), "niql_remote_send_complete")


# NIQL rc8.16 (ABI 1.12): the measure with a TCP endpoint as its second leg
# (niql_remote_measure_time2 and _answer2). niql_remote_measure.choice says which
# leg won, and .why why (NIQL_REMOTE_MEASURE_* and NIQL_REMOTE_M_*).
_MEASURE_CHOICES = {1: "rdma", 3: "tcp"}
_MEASURE_WHY = {1: "faster", 2: "tie", 3: "failed"}
# The round trips the measure keeps per side (NIQL's default). A call takes
# 2 * (rounds + 1) steps, each a probe's round trip and then the probe gap.
MEASURE_ROUNDS = 8
MEASURE_STEPS = 2 * (MEASURE_ROUNDS + 1)


def _measured(lib: types.SimpleNamespace, measure: _Measure) -> Measured:
    need = lib.measure_describe(ctypes.byref(measure), None, 0)
    text = ctypes.create_string_buffer(max(need, 0) + 1)
    lib.measure_describe(ctypes.byref(measure), text, len(text))
    return Measured(
        choice=_MEASURE_CHOICES.get(measure.choice) if measure.status == 0 else None,
        why=_MEASURE_WHY.get(measure.why, "failed"),
        status=measure.status,
        rdma_ns=measure.ep_ns,
        tcp_ns=measure.fd_ns,
        line=text.value.decode(),
    )


def measure(
    pairs: Sequence[tuple[Channel, Channel]], gap_ns: int, deadline: float
) -> list[Measured]:
    """Time each pair's RDMA queue pair against its TCP channel, all pairs at once.

    The leader's side (``niql_remote_measure_time2``): each pair is its two
    sending channels to one follower, which answers at the same point of its
    setup (:func:`measure_answer`). Each pair's probes go out interleaved on
    the two channels and the replies come back on the TCP channel's own
    connection, so the two medians differ by the two wakes alone; the lower
    median wins, and RDMA keeps a tie. The probes go ``gap_ns`` apart (the
    largest of the pairs' ``PairChoice.measure_gap_ns``), so each follower's
    CPUs idle before each probe as deeply as between real wakes; the call
    takes about ``MEASURE_STEPS`` gaps. Afterwards nothing of the measure is
    left on either channel. A pair without a verdict (its ``status``) left
    neither channel's stream in a known state: close both.

    Raises:
        OSError: The arguments were refused (NIQL's ``-EINVAL``).
    """
    lib = remote_library()
    count = len(pairs)
    eps = (ctypes.c_void_p * count)(*[rdma._ep.value for rdma, _ in pairs])
    tcp_eps = (ctypes.c_void_p * count)(*[tcp._ep.value for _, tcp in pairs])
    out = (_Measure * count)()
    for entry in out:
        entry.size = ctypes.sizeof(_Measure)
    options = _MeasureOptions(
        size=ctypes.sizeof(_MeasureOptions),
        rounds=MEASURE_ROUNDS,
        gap_ns=gap_ns,
        deadline_ns=_deadline_ns(deadline),
    )
    _check(
        lib.measure_time2(eps, tcp_eps, count, ctypes.byref(options), out),
        "niql_remote_measure_time2",
    )
    return [_measured(lib, entry) for entry in out]


def measure_answer(channel: Channel, tcp_channel: Channel, deadline: float) -> Measured:
    """A follower's side of :func:`measure`: its RDMA and TCP receiving channels.

    It waits for each probe in that channel's own receive, as its waiting
    thread does, and returns the leader's verdict.

    Raises:
        OSError: The arguments were refused (NIQL's ``-EINVAL``).
    """
    lib = remote_library()
    out = _Measure(size=ctypes.sizeof(_Measure))
    result = lib.measure_answer2(
        channel._ep, tcp_channel._ep, _deadline_ns(deadline), ctypes.byref(out)
    )
    if result == -errno.EINVAL:
        _check(result, "niql_remote_measure_answer2")
    return _measured(lib, out)


# NIQL's wake group (NIQL rc8.9, ABI 1.6): the leader's notice to every remote
# follower and the same-node word in one call. Nothing in it waits, so the
# executor thread keeps the GIL through it (ctypes.PyDLL).
_WAKE_STORE = 0x1


class _WakeWord(ctypes.Structure):
    """``niql_wake_word`` (niql_remote.h)."""

    _fields_ = [
        ("word", ctypes.c_void_p),
        ("waiters", ctypes.c_void_p),
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class _GroupOptions(ctypes.Structure):
    """``niql_wake_group_opts`` (niql_remote.h)."""

    _fields_ = [
        ("size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("n_eps", ctypes.c_uint32),
        ("n_fds", ctypes.c_uint32),
        ("n_words", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("eps", ctypes.POINTER(ctypes.c_void_p)),
        ("fds", ctypes.POINTER(ctypes.c_int)),
        ("words", ctypes.POINTER(_WakeWord)),
    ]


_GROUP_CALL = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_int64),
]
_GROUP_SIGNATURES = {
    # name: (restype, argtypes, releases the GIL)
    "niql_wake_group_create": (
        ctypes.c_int32,
        [ctypes.POINTER(_GroupOptions), ctypes.POINTER(ctypes.c_void_p)],
        False,
    ),
    "niql_wake_group_send": (ctypes.c_int32, _GROUP_CALL, False),
    "niql_wake_group_close": (ctypes.c_int32, [ctypes.c_void_p], False),
    "niql_wake_group_free": (None, [ctypes.c_void_p], False),
}


@functools.cache
def _load_group(path: str) -> types.SimpleNamespace:
    return bind_native(path, _GROUP_SIGNATURES, "niql_wake_group_")


def group_library() -> types.SimpleNamespace:
    """Load NIQL's wake group from the helper's library.

    The group sends on the endpoints that library's ``niql_remote`` opened, so
    it must come from the same library.

    Raises:
        OSError: The library cannot be loaded or does not export them.
    """
    return _load_group(os.environ.get(_LIBRARY_ENV) or _TH_COMMON_LIBRARY)


class NoticeFanout:
    """The leader's notice to every follower in one wake group call.

    The group's members are the remote followers' channels, in rank order (NIQL
    posts to the RDMA ones first, then sends to the TCP ones), and the
    same-node group's word if given. :meth:`prepare` seals records for every
    remote follower ahead of time, at the idle boundary, so that :meth:`send`
    runs no MAC and no per-follower Python: one ``niql_wake_group_send`` posts
    or sends each follower's notice, then publishes the same-node value. A
    record that was not prepared is sealed when it is sent. A TCP frame the
    kernel takes in part, or not at all, is finished as :meth:`Channel.send`
    finishes one; :meth:`send_nowait` finishes nothing, for a sender that must
    not wait for a follower.

    Args:
        library: :func:`group_library`'s functions.
        followers: The leader's ``(rank, channel, key)`` per remote follower,
            in rank order.
        word: The same-node group's value word and waiter count
            (:meth:`NodeWakeGroup.wake_word`), or ``None``. The word must
            outlive the group: :meth:`close` comes first.

    Raises:
        OSError: The group cannot be created.
    """

    def __init__(
        self,
        library: types.SimpleNamespace,
        followers: list[tuple[int, Channel, bytes]],
        word: tuple[int, int | None] | None,
    ) -> None:
        self._library = library
        self._channels = [channel for _, channel, _ in followers]
        self._keys = [key for _, _, key in followers]
        self._words = 0 if word is None else 1
        remote = max(len(self._channels), 1)
        self._lengths = (ctypes.c_uint32 * remote)(*([NOTICE_BYTES] * remote))
        self._results = (ctypes.c_int64 * (remote + 1))()
        eps = (ctypes.c_void_p * remote)(*[channel._ep.value for channel in self._channels])
        words = (_WakeWord * 1)()
        if word is not None:
            words[0].word, words[0].waiters, words[0].flags = word[0], word[1], _WAKE_STORE
        options = _GroupOptions(
            size=ctypes.sizeof(_GroupOptions),
            n_eps=len(self._channels),
            n_words=self._words,
            eps=eps,
            words=words,
        )
        self._group = ctypes.c_void_p()
        _check(
            library.create(ctypes.byref(options), ctypes.byref(self._group)),
            "niql_wake_group_create",
        )
        self._prepared: dict[bytes, tuple[list[bytes], ctypes.Array]] = {}
        self.publishes = 0
        """Same-node values published through the group."""
        self.wakes = 0
        """Of those, the ones that found a waiter and made the wake call."""

    def _seal(self, record: bytes) -> tuple[list[bytes], ctypes.Array]:
        sealed = [seal(key, record) for key in self._keys]
        # Each pointer refers into its bytes object, which ``sealed`` keeps alive.
        return sealed, (ctypes.c_void_p * max(len(sealed), 1))(
            *[ctypes.cast(ctypes.c_char_p(notice), ctypes.c_void_p).value for notice in sealed]
        )

    def prepare(self, records: list[bytes]) -> None:
        """Seal ``records`` for every follower; replaces what was prepared.

        Args:
            records: Notice records (:func:`notice_record`) likely to be sent next.
        """
        self._prepared = {record: self._seal(record) for record in records}

    def send(self, record: bytes, value: int = 0) -> None:
        """Send ``record`` to every remote follower, then publish ``value`` on the word.

        When the call sends every frame whole, no follower needs Python.
        Otherwise each follower's torn or refused frame is finished, all by one
        deadline ``_FINISH_S`` away, and one follower's failure stops neither
        the others' nor the publish's count: the first failure is raised after
        them.

        Args:
            record: The notice record (:func:`notice_record`).
            value: The same-node value, from 1 to ``MAX_WAKE_VALUE``; ignored
                without a word.

        Raises:
            OSError: The call failed, else the first follower's send or the
                publish that failed.
        """
        sealed, result = self._send_group(record, value)
        failure = None
        if result:  # how many members did not take their frame whole, or failed their wake
            deadline = time.monotonic() + _FINISH_S
            for k, channel in enumerate(self._channels):
                try:
                    _finish_send(channel, sealed[k], self._results[k], deadline)
                except OSError as error:
                    failure = failure or error
        try:
            self._settle_word()
        except OSError as error:
            failure = failure or error
        if failure is not None:
            raise failure

    def send_nowait(self, record: bytes, value: int = 0) -> bool:
        """Send ``record`` as far as each follower's transport takes it now, then publish ``value``.

        :meth:`send`'s one wake group call, which never waits, and nothing
        after it, so no follower can hold the caller up. A frame that a TCP
        endpoint took in part stays in the endpoint, which sends its rest
        before its next frame; one that an endpoint took none of, or that
        failed, does not go.

        Args:
            record: The record (:func:`notice_record` or :func:`pace_record`).
            value: The same-node value, from 1 to ``MAX_WAKE_VALUE``; ignored
                without a word.

        Returns:
            Whether every remote follower took its frame whole.

        Raises:
            OSError: The call failed, or the publish did.
        """
        self._send_group(record, value)
        self._settle_word()
        return all(self._results[k] == 0 for k in range(len(self._channels)))

    def _send_group(self, record: bytes, value: int) -> tuple[list[bytes], int]:
        """One ``niql_wake_group_send`` of ``record``, sealed per follower, and ``value``.

        Returns:
            The sealed frames, in follower order, and how many members did not
            take their frame whole or failed their wake.

        Raises:
            OSError: The call failed.
        """
        entry = self._prepared.get(record)
        # The pointers point into ``sealed``, which stays referenced through the call.
        sealed, pointers = entry if entry is not None else self._seal(record)
        result = self._library.send(
            self._group, pointers, self._lengths, value if self._words else 0, self._results
        )
        if result < 0:
            raise OSError(-result, os.strerror(-result))
        return sealed, result

    def _settle_word(self) -> None:
        if self._words:
            woken = self._results[len(self._channels)]
            if woken < 0:
                raise OSError(-woken, os.strerror(-woken))
            self.publishes += 1
            self.wakes += woken

    def close(self) -> None:
        """Close and free the group; its members stay open. Closing twice is allowed."""
        if self._group.value is not None:
            self._library.free(self._group)
            self._group = ctypes.c_void_p()


def probe(argv: list[str] | None = None) -> int:
    """Print which RDMA card each GPU of this host would receive on, read-only.

    ``python3 -m tensorrt_llm._torch.pyexecutor.remote_wake --probe [--gpu BDF]
    [--local-ip IP] [--devices A,B] [--job-devices LIST] [--sys-root DIR]``:
    for each GPU (or only ``--gpu``), the same line a remote follower logs at
    setup (its choice and why, then every card with its tier or reason, PCIe
    distance, address, VRF, evidence and never rules, and netdevs), then one
    JSON line with every card. The helper library comes from
    ``TLLM_REMOTE_WAKE_LIBRARY`` or TensorRT-LLM's ``libth_common.so``. Reads
    ``/sys`` and ``/proc`` only; needs no root, GPU or network, and changes
    nothing.
    """
    import argparse
    import dataclasses
    import json
    import sys

    parser = argparse.ArgumentParser(prog="remote_wake --probe", description=probe.__doc__)
    parser.add_argument("--probe", action="store_true", required=True)
    parser.add_argument("--gpu", help="one GPU's PCI address (default: every GPU)")
    parser.add_argument("--local-ip", help="an address to prefer, whose GID a RoCE card uses")
    parser.add_argument("--devices", help="device names that replace the rule, in order")
    parser.add_argument(
        "--job-devices",
        help="the job's device list in NCCL_IB_HCA's syntax (default: the environment's; '': none)",
    )
    parser.add_argument("--sys-root", help="a fake /sys and /proc root (tests)")
    args = parser.parse_args(argv)
    options = dict(
        local_ip=args.local_ip,
        devices=args.devices,
        sys_root=args.sys_root,
        job_devices=args.job_devices,
    )
    # Every read comes first, so a failed one prints only its diagnostic: no line of a GPU and no
    # JSON line.
    try:
        everything = topology(args.gpu, **options)
        gpus = [args.gpu] if args.gpu else _topology_gpus(args.sys_root) or [None]
        views = [(gpu, topology(gpu, **options)) for gpu in gpus]
    except OSError as error:
        print(f"remote_wake --probe: {error}", file=sys.stderr)
        return 1
    host = socket.gethostname().split(".")[0]
    out = {
        "host": host,
        "cards": [dataclasses.asdict(card) for card in everything.cards],
        "gpus": [],
    }
    for gpu, seen in views:
        print(f"{host} GPU {gpu or 'unknown'}: {seen.line}")
        out["gpus"].append(
            {
                "gpu": gpu,
                "numa": seen.numa,
                "choice": None if seen.choice is None else seen.choice.device,
                "why": seen.why,
                "tiers": {
                    f"{card.device}:{card.port}": card.tier or card.why for card in seen.cards
                },
            }
        )
    print("JSON " + json.dumps(out, sort_keys=True))
    return 0


def _topology_gpus(sys_root: str | None) -> list[str]:
    """Every GPU's PCI address, as the topology lists them."""
    lib = remote_library()
    out = _Topology(size=ctypes.sizeof(_Topology))
    options = _TopologyOptions(
        size=ctypes.sizeof(_TopologyOptions),
        cpu=-1,
        numa=-1,
        sys_root=None if sys_root is None else sys_root.encode(),
    )
    _check(lib.topology(ctypes.byref(options), ctypes.byref(out)), "niql_remote_topology")
    return [out.gpus[index].pci.decode() for index in range(out.ngpus)]


if __name__ == "__main__":
    import sys

    sys.exit(probe(sys.argv[1:]))

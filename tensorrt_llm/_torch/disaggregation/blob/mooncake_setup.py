# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opening Mooncake from a store config: the deployment glue around the store client.

A store config has two sections, both read here: ``blob`` into ``BlobConfig``, and ``mooncake``.

Mooncake reads its own environment variables, some once per process (``MOONCAKE_STORE_CHECKSUM``),
some per client (``MC_STORE_MEMCPY``) and ``MC_TCP_PROTO`` on every transfer; this module logs them
before setup and sets the two RPC timeouts (the call timeout from the config, the connect timeout
to RPC_CONNECT_TIMEOUT_MS) and, unless set, ``MC_HANDSHAKE_MAX_LENGTH``. ``open_sdk`` refuses what
the store worker's rules do not cover: TCP's legacy framing, the local hot cache, the newer transfer
engine and any SDK build other than the pinned ones.

``StoreSegment`` is host memory a process gives the store: a segment that holds any process's
objects.

Over RDMA, a process that used ibverbs before its first Mooncake client (importing
``tensorrt_llm`` does) logs ``RDMA context setup failed: fork compatibility: Invalid argument``
once: ``ibv_fork_init`` only works before any other verbs call. It is harmless on Linux 5.13 and
later, which copy pinned pages on fork, and the devices come up normally.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import pathlib
import socket
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional

import yaml

from tensorrt_llm.logger import logger

from .config import BlobConfig

__all__ = [
    "MooncakeConfig",
    "ProviderReady",
    "StoreSegment",
    "fastest_active_rdma_devices",
    "load_store_config",
    "open_sdk",
    "read_provider_ready_file",
]

SDK_DISTRIBUTION = "mooncake-transfer-engine-cuda13"  # the one TensorRT-LLM installs
# The builds of SDK_VERSION the store worker's rules were read for: one source tree, built with
# CUDA 13, CUDA 12 or no CUDA. All three compile the client class the store worker mirrors alike.
PINNED_SDK_DISTRIBUTIONS = (
    SDK_DISTRIBUTION,
    "mooncake-transfer-engine",
    "mooncake-transfer-engine-non-cuda",
)
SDK_VERSION = "0.3.13"
IB_SYSFS_ROOT = "/sys/class/infiniband"
# The host's IPv4 routes, one per line after a header: interface, destination (hex), ...
IPV4_ROUTES = "/proc/net/route"
DEFAULT_DESTINATION = "00000000"
MASTER_WAIT_S = 60.0
MASTER_RETRY_S = 0.5
# How long one connection to the master may take; short, as ``open_sdk`` first waits
# (MASTER_WAIT_S) until the master accepts connections.
RPC_CONNECT_TIMEOUT_MS = 5_000
SECTIONS = ("blob", "mooncake")
# Keys an older store config may carry that nothing reads any more: logged and ignored.
IGNORED_MOONCAKE_KEYS = ("driver",)
# The tensorrt_llm.mooncake_store_worker API this code speaks (its API_VERSION, bindings.cpp
# kApiVersion): a module built from other sources is refused at startup.
STORE_WORKER_API_VERSION = 10
# The longest handshake message a process accepts. A process's first transfer with another sends
# its transfer descriptor, which lists every buffer it registered: under GPU Direct thousands of KV
# cache pieces. Mooncake drops a longer message than MC_HANDSHAKE_MAX_LENGTH (1 MiB unless set, at
# most 128 MiB), which it reads once per process.
HANDSHAKE_MAX_BYTES = 64 << 20
# How long a segment being unmounted stays readable (StoreSegment.begin_unmount): a get that misses
# after it costs a request its fetch, nothing more.
UNMOUNT_GRACE_S = 2
# Mooncake frees a segment unmounted gracefully this long after its grace ended, once the master
# confirms (client_service.cpp, Client::StartGracefulUnmountTimer): a get that found the segment
# before the grace ended has that long to finish.
MOONCAKE_UNMOUNT_CLEANUP_S = 10
# Slack after Mooncake's cleanup, for the master's confirmation and the free itself.
_UNMOUNT_MARGIN_S = 1
# A segment's location hint: Mooncake reads the NUMA node from the memory itself.
_ANY_LOCATION = "*"

# Logged before setup, as Mooncake will read them.
_LOGGED_ENVIRONMENT = (
    "MC_RPC_TIMEOUT_MS",
    "MC_RPC_CONNECT_TIMEOUT_MS",
    "MC_HANDSHAKE_MAX_LENGTH",
    "MC_STORE_MEMCPY",
    "MOONCAKE_STORE_CHECKSUM",
    "WITH_NVIDIA_PEERMEM",
    "MC_TCP_SLICE_SIZE",
    "MC_TCP_PROTO",
    "MC_STORE_LOCAL_HOT_CACHE_SIZE",
)
# Reserved for documentation (RFC 5737): a datagram socket connected to it reveals the route off
# this host without sending anything.
_ROUTE_PROBE_ENDPOINT = ("192.0.2.1", 9)


@dataclass(frozen=True)
class MooncakeConfig:
    """The ``mooncake`` section of a store config.

    Attributes:
        master_server_address: The master's ``host:port``.
        global_segment_size: Bytes of this process's memory that ``setup`` mounts to hold pool
            objects; the objects in it go when the process does. 0 by default: servers and
            providers give the store memory through ``StoreSegment`` instead.
        protocol: ``"rdma"`` or ``"tcp"``.
        device_name: Comma-separated RDMA devices; empty picks the compute fabric's fastest active
            ones (``fastest_active_rdma_devices``).
        local_hostname: The address peers reach this process at; empty takes the address the
            route to the master leaves from.
        metadata_server: Where segments are described; ``P2PHANDSHAKE`` needs no server.
        local_buffer_size: Bytes the SDK allocates, pins and registers for its copying calls,
            which the store worker never makes; 0 by default, allocating none.
        rpc_timeout_ms: How long one call to the master may take. It bounds the store calls
            that take no deadline of their own, an existence check say.
        preferred_segments: Segment names (a provider's ``host:port``, as its ``--ready_file``
            names it) puts prefer, one per NUMA node of the host: entry ``i`` is the one preferred
            by a process whose GPU sits on NUMA node ``i`` (``preferred_segment_of_gpu``), which
            its caller passes to the store client; on a fabric whose planes follow the CPU
            sockets, the provider on that socket's plane. Empty by default: the master places
            every object (at random among segments with room). A YAML list is accepted.
    """

    master_server_address: str
    global_segment_size: int = 0
    protocol: str = "rdma"
    device_name: str = ""
    local_hostname: str = ""
    metadata_server: str = "P2PHANDSHAKE"
    local_buffer_size: int = 0
    rpc_timeout_ms: int = 10_000
    preferred_segments: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        segments = self.preferred_segments
        if isinstance(segments, str) or not isinstance(segments, (list, tuple)):
            raise ValueError(f"preferred_segments must be a list of str, got {segments!r}")
        if not all(isinstance(segment, str) and segment for segment in segments):
            raise ValueError(f"preferred_segments must be non-empty str, got {segments!r}")
        object.__setattr__(self, "preferred_segments", tuple(segments))
        for name in ("master_server_address", "device_name", "local_hostname", "metadata_server"):
            if not isinstance(getattr(self, name), str):
                raise ValueError(f"{name} must be a str, got {getattr(self, name)!r}")
        if self.protocol not in ("rdma", "tcp"):
            raise ValueError(f"protocol must be rdma or tcp, got {self.protocol!r}")
        for name, least in (
            ("global_segment_size", 0),
            ("local_buffer_size", 0),
            ("rpc_timeout_ms", 1),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < least:
                raise ValueError(f"{name} must be an int of at least {least}, got {value!r}")


def load_store_config(config: str | os.PathLike | Mapping) -> tuple[BlobConfig, MooncakeConfig]:
    """Reads a store config: a YAML file, or the mapping parsed from one.

    Returns:
        The ``blob`` section (defaults when absent) and the ``mooncake`` section.

    A ``mooncake`` key of IGNORED_MOONCAKE_KEYS is logged and ignored.

    Raises:
        ValueError: An unknown section or key, a missing ``mooncake`` section or required key, or
            a value of the wrong type.
    """
    if isinstance(config, Mapping):
        document, name = config, "store config"
    else:
        with open(config) as file:
            document = yaml.safe_load(file)
        name = f"store config {config}"
    if not isinstance(document, Mapping):
        raise ValueError(f"{name} is not a mapping")
    unknown = sorted(set(document) - set(SECTIONS))
    if unknown:
        raise ValueError(f"{name}: unknown sections {unknown}; it has {list(SECTIONS)}")
    blob, section = document.get("blob") or {}, document.get("mooncake")
    if not isinstance(blob, Mapping) or not isinstance(section, Mapping):
        raise ValueError(f"{name}: 'mooncake' is a required mapping, 'blob' an optional one")
    ignored = sorted(set(section) & set(IGNORED_MOONCAKE_KEYS))
    if ignored:
        logger.warning(f"{name}, section 'mooncake': ignoring {ignored}, which nothing reads")
        section = {key: value for key, value in section.items() if key not in ignored}
    try:
        mooncake = MooncakeConfig(**section)
    except (TypeError, ValueError) as error:  # an unknown or missing key, or a bad value
        raise ValueError(f"{name}, section 'mooncake': {error}") from error
    try:
        return BlobConfig(**blob), mooncake
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name}, section 'blob': {error}") from error


def open_sdk(config: MooncakeConfig) -> Any:
    """Opens a set-up ``MooncakeDistributedStore``, on the builder thread: ``setup`` holds the GIL
    while it starts the transfer engine and connects to the master. Sets the process's
    ``MC_RPC_TIMEOUT_MS`` from ``config``, ``MC_RPC_CONNECT_TIMEOUT_MS`` and, unless set,
    ``MC_HANDSHAKE_MAX_LENGTH`` first: every process may receive another's descriptor, one with a
    segment from each process that reads it.

    Raises:
        ValueError: TCP would use its legacy framing, the local hot cache is on, or the newer
            transfer engine is selected.
        ImportError: ``mooncake.store`` does not import, or is not a pinned build of SDK_VERSION.
        TimeoutError: The master does not accept connections.
        RuntimeError: ``setup`` failed; the half-open client is closed.
    """
    _refuse_legacy_tcp_framing(config.protocol)
    _refuse_hot_cache()
    _refuse_newer_transfer_engine()
    # Mooncake reads both when a client is created; unset, each is 30 s.
    os.environ["MC_RPC_TIMEOUT_MS"] = str(config.rpc_timeout_ms)
    os.environ["MC_RPC_CONNECT_TIMEOUT_MS"] = str(RPC_CONNECT_TIMEOUT_MS)
    os.environ.setdefault("MC_HANDSHAKE_MAX_LENGTH", str(HANDSHAKE_MAX_BYTES))
    _log_environment()
    try:
        import mooncake.store as sdk
    except ImportError as error:
        raise ImportError(_sdk_missing(error)) from error
    _require_pinned_sdk(sdk)
    _wait_for_master(config.master_server_address)
    store = sdk.MooncakeDistributedStore()
    code = store.setup(
        config.local_hostname or _local_address(config.master_server_address),
        config.metadata_server,
        config.global_segment_size,
        config.local_buffer_size,
        config.protocol,
        _devices(config),
        config.master_server_address,
    )
    if code != 0:
        store.close()  # no registration and no call in flight yet, unlike a client in service
        raise RuntimeError(
            f"Mooncake setup failed with {code} (master {config.master_server_address}, "
            f"protocol {config.protocol})"
        )
    return store


@dataclass
class StoreSegment:
    """Host memory this process gives the store: a segment of fresh, pinned memory that the master
    places objects in and other clients read and write directly.

    Unmounting takes two calls. ``begin_unmount``: no new object lands here, and the objects here
    stay readable for UNMOUNT_GRACE_S; after that the master drops them and gets miss. Mooncake
    keeps the memory registered MOONCAKE_UNMOUNT_CLEANUP_S longer for gets already under way, then
    frees it. ``wait_until_freed`` returns after that; then the process may exit.

    Rules: never ``close()`` the client, nor end the process before ``wait_until_freed`` returns:
    either frees the memory under a reader's get, that get fails without proof that its transfers
    ended, and the reader's process ends. Mount at most once per client: a later segment would go
    by the same name (the client's address), where a peer's retried read of an old object could
    land.
    """

    store: Any  # the MooncakeDistributedStore that mounted the memory
    segment_ids: list[str]
    # When Mooncake will have freed the memory (time.monotonic()); None until an unmount was taken.
    _freed_at: Optional[float] = field(default=None, init=False)

    @classmethod
    def mount(cls, store: Any, nbytes: int, protocol: str) -> StoreSegment:
        """Mounts ``nbytes`` of fresh host memory as a segment of ``store``, a client opened with
        no segment of its own (``global_segment_size`` 0). Mooncake rounds the size up to whole
        allocator slabs.

        Raises:
            RuntimeError: Mooncake did not mount it.
        """
        mounted = store.allocate_and_mount_segment(nbytes, protocol, _ANY_LOCATION)
        if mounted["ret"] != 0:
            raise RuntimeError(
                f"mooncake: mounting {nbytes} bytes of host memory failed with {mounted['ret']}"
            )
        return cls(store, list(mounted["segment_ids"]))

    def begin_unmount(self) -> None:
        """Stops new objects landing in the segment; the old ones stay readable for
        UNMOUNT_GRACE_S. If the master refuses, this still waits: a mount is several Mooncake
        segments, each unmounted on its own, and the code is the first one's error, so others may
        be unmounting."""
        code = self.store.unmount_and_free_segment(self.segment_ids, UNMOUNT_GRACE_S)
        if code != 0:
            logger.error(
                f"mooncake: the master refused to unmount the segment (code {code}); waiting anyway"
            )
        self._freed_at = (
            time.monotonic() + UNMOUNT_GRACE_S + MOONCAKE_UNMOUNT_CLEANUP_S + _UNMOUNT_MARGIN_S
        )

    def wait_until_freed(self) -> None:
        """Sleeps until Mooncake has freed the memory; returns at once if no unmount was taken."""
        if self._freed_at is not None:
            time.sleep(max(0.0, self._freed_at - time.monotonic()))


@dataclass(frozen=True)
class ProviderReady:
    """What a provider's ready file (``trtllm-serve mooncake_provider --ready_file``) says.

    Attributes:
        segment_name: The provider client's ``host:port``: what a put names to prefer its segment.
        segment_bytes: The bytes the provider gave the pool.
        segment_ids: The Mooncake segments its memory was mounted as.
    """

    segment_name: str
    segment_bytes: int
    segment_ids: tuple[str, ...] = ()


def read_provider_ready_file(path: str | os.PathLike) -> Optional[ProviderReady]:
    """The provider ready file at ``path``, or None while it does not exist. The provider writes it
    whole or not at all (a rename), so a file that exists is complete.

    Raises:
        ValueError: The file is not a JSON object with a non-empty ``segment_name`` and a positive
            int ``segment_bytes``.
    """
    try:
        text = pathlib.Path(path).read_text()
    except FileNotFoundError:
        return None
    try:
        record = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"provider ready file {path} is not JSON: {error}") from error
    if not isinstance(record, dict):
        raise ValueError(f"provider ready file {path} is not a JSON object")
    name, nbytes = record.get("segment_name"), record.get("segment_bytes")
    ids = record.get("segment_ids", [])
    if not isinstance(name, str) or not name:
        raise ValueError(
            f"provider ready file {path}: segment_name {name!r} is not a non-empty str"
        )
    if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes <= 0:
        raise ValueError(
            f"provider ready file {path}: segment_bytes {nbytes!r} is not a positive int"
        )
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        raise ValueError(f"provider ready file {path}: segment_ids {ids!r} is not a list of str")
    return ProviderReady(name, nbytes, tuple(ids))


def gpu_numa_node(pci_bus_id: str, devices_dir: str = "/sys/bus/pci/devices") -> Optional[int]:
    """The NUMA node of the PCI device ``pci_bus_id`` (``domain:bus:device.function``), from
    sysfs (``devices_dir``); None where the host does not tell."""
    path = pathlib.Path(devices_dir) / pci_bus_id.lower() / "numa_node"
    try:
        node = int(path.read_text().strip())
    except (OSError, ValueError):
        return None
    return node if node >= 0 else None


def preferred_segment_of_gpu(segments: Sequence[str], numa_node: Optional[int]) -> tuple[str, ...]:
    """The segment a process whose GPU sits on ``numa_node`` prefers among ``segments`` (one per
    NUMA node, in node order): none where the node is unknown or has no entry, so the master
    places its objects. Indexing by NUMA node rather than by CUDA device keeps a process on its
    own socket whatever device order or ``CUDA_VISIBLE_DEVICES`` it runs under."""
    if not segments or numa_node is None or numa_node >= len(segments):
        return ()
    return (segments[numa_node],)


def _refuse_legacy_tcp_framing(protocol: str) -> None:
    """Under ``MC_TCP_PROTO=1`` a TCP write completes once its last chunk is in the local socket
    buffer, so a put could be READY before its bytes landed. The SDK reads the variable on every
    transfer: setting it after this check goes unnoticed."""
    if protocol == "tcp" and os.environ.get("MC_TCP_PROTO") == "1":
        raise ValueError("MC_TCP_PROTO=1 selects TCP framing that reports writes before they land")


def _refuse_hot_cache() -> None:
    """The SDK copies the slot a get read into its hot cache before it checks the read lease, and
    never drops the copy when the master evicts the object. So a read answered LEASE_EXPIRED, torn
    by a reuse of the object's memory, stays cached; once the key is put again, every get of it
    here is served those bytes as a whole object. Every value but empty or "0" is refused: the SDK
    reads it with ``stoull``, which also turns the cache on for values like "64MB" or " 64"."""
    if os.environ.get("MC_STORE_LOCAL_HOT_CACHE_SIZE", "0").strip() not in ("", "0"):
        raise ValueError("MC_STORE_LOCAL_HOT_CACHE_SIZE turns on a cache that can serve torn reads")


def _refuse_newer_transfer_engine() -> None:
    """Either variable, set to any value, makes the SDK build its transfer engine on TENT, whose
    completion rules the store worker was not read against. The SDK reads them when a client is set
    up."""
    selected = [name for name in ("MC_USE_TENT", "MC_USE_TEV1") if name in os.environ]
    if selected:
        raise ValueError(
            f"{' and '.join(selected)} set: Mooncake would use its TENT transfer engine, which the "
            "store worker does not support; unset it"
        )


def _log_environment() -> None:
    values = ", ".join(f"{name}={os.environ.get(name, '<unset>')}" for name in _LOGGED_ENVIRONMENT)
    logger.info(f"mooncake: environment at setup: {values}")


def _sdk_missing(error: ImportError) -> str:
    hint = f"Install {SDK_DISTRIBUTION}=={SDK_VERSION} and put it before NIXL on the path."
    shadow = getattr(sys.modules.get("mooncake"), "__file__", None)
    if shadow:
        hint = f"The 'mooncake' found is {shadow}; NIXL ships one that shadows the SDK's. {hint}"
    return f"cannot import mooncake.store ({error}). {hint}"


def _require_pinned_sdk(sdk: Any) -> None:
    """The store worker's code mapping and access-end rules were read from SDK_VERSION; on another
    version a put could return before its transfer ended, and a revoke then free space a transfer
    still writes. So the imported ``mooncake.store`` must be a file of one of
    PINNED_SDK_DISTRIBUTIONS at SDK_VERSION, not of another version, a source tree or a shadowing
    package."""
    file = getattr(sdk, "__file__", None)
    found = []
    for name in PINNED_SDK_DISTRIBUTIONS:
        try:
            build = importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            continue
        if file is not None and _lists_file(build, file):
            if build.version == SDK_VERSION:
                return
            found.append(f"{name}=={build.version}")
    raise ImportError(
        f"mooncake.store ({file}) comes from {', '.join(found) or 'no pinned distribution'}; the "
        f"store worker supports only {SDK_VERSION} of {' / '.join(PINNED_SDK_DISTRIBUTIONS)}. "
        f"Install {SDK_DISTRIBUTION}=={SDK_VERSION}."
    )


def _lists_file(build: importlib.metadata.Distribution, file: str) -> bool:
    path = pathlib.Path(file).resolve()
    return any(pathlib.Path(build.locate_file(f)).resolve() == path for f in build.files or ())


# Three deployment helpers, with the same rules as the Mooncake connector's
# (pyexecutor/connectors/mooncake_store: master.py and config.py), which this package cannot import.


def _devices(config: MooncakeConfig) -> str:
    """``device_name``, or for RDMA left empty the compute fabric's fastest active devices."""
    if config.device_name or config.protocol != "rdma":
        return config.device_name
    detected = fastest_active_rdma_devices(IB_SYSFS_ROOT, IPV4_ROUTES)
    if not detected:
        logger.warning(f"mooncake: no active RDMA device of a compute fabric under {IB_SYSFS_ROOT}")
    return ",".join(detected)


def fastest_active_rdma_devices(
    sysfs_root: str = IB_SYSFS_ROOT, routes: str = IPV4_ROUTES
) -> list[str]:
    """The active RDMA devices of the compute fabric at the highest rate. InfiniBand where the host
    has any: its Ethernet ports share an HCA and serve storage or management. Else RoCE (an
    Ethernet link layer), less the ports whose interface, or one stacked on it (a bond, a VLAN),
    carries the default IPv4 route: that is the front-end network (a GB300 node's eth0, at the rate
    of its four RoCE rails). Assumed: the front end carries the host's default IPv4 route; where it
    does not (no IPv4 default route, or one through a rail), ``device_name`` names the devices."""
    try:
        devices = sorted(os.listdir(sysfs_root))
    except OSError:
        return []
    infiniband, roce = {}, {}
    for device in devices:
        port = os.path.join(sysfs_root, device, "ports", "1")
        link, state = _read_attribute(port, "link_layer"), _read_attribute(port, "state")
        rate = _read_attribute(port, "rate").split()  # "400 Gb/sec (4X NDR)"
        if "ACTIVE" not in state or not rate or not rate[0].isdigit():
            continue
        if link == "InfiniBand":
            infiniband[device] = int(rate[0])
        elif link == "Ethernet":
            roce[device] = int(rate[0])
    rates = infiniband
    if not rates:
        front_end = _default_route_interfaces(routes)
        rates = {d: rate for d, rate in roce.items() if not front_end & _interfaces(sysfs_root, d)}
    fastest = max(rates.values(), default=None)
    return [device for device, rate in rates.items() if rate == fastest]


def _interfaces(sysfs_root: str, device: str) -> set[str]:
    """The network interfaces of an RDMA device and those stacked on them, such as a bond or a
    VLAN: sysfs links an interface to each one above it as ``upper_<name>``."""
    net = os.path.join(sysfs_root, device, "device", "net")
    pending = [(name, os.path.join(net, name)) for name in _entries(net)]
    names = set()
    while pending:
        name, path = pending.pop()
        names.add(name)
        pending += [
            (entry.removeprefix("upper_"), os.path.join(path, entry))
            for entry in _entries(path)
            if entry.startswith("upper_")
        ]
    return names


def _entries(directory: str) -> list[str]:
    try:
        return os.listdir(directory)
    except OSError:
        return []


def _default_route_interfaces(routes: str) -> set[str]:
    """The interfaces the host's default IPv4 routes leave through."""
    try:
        with open(routes) as file:
            entries = [line.split() for line in file.read().splitlines()[1:]]
    except OSError:
        return set()
    return {entry[0] for entry in entries if len(entry) > 1 and entry[1] == DEFAULT_DESTINATION}


def _read_attribute(directory: str, name: str) -> str:
    try:
        with open(os.path.join(directory, name)) as file:
            return file.read().strip()
    except OSError:
        return ""


def _local_address(master: str) -> str:
    """The address the route to the master leaves from. Not ``gethostbyname(gethostname())``,
    which answers 127.0.1.1 where /etc/hosts maps the host's name to loopback."""
    for endpoint in (_split_address(master), _ROUTE_PROBE_ENDPOINT):
        if endpoint is None:
            continue
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                probe.connect(endpoint)
                address = probe.getsockname()[0]
        except OSError:
            continue
        if not address.startswith("127."):
            return address
    return socket.gethostbyname(socket.gethostname())


def _wait_for_master(address: str) -> None:
    """Turns an unreachable master into one line naming it, instead of a bare code from setup."""
    endpoint = _split_address(address)
    if endpoint is None:
        logger.warning(f"mooncake: cannot check master_server_address {address!r}: not host:port")
        return
    deadline = time.monotonic() + MASTER_WAIT_S
    while True:
        try:
            with socket.create_connection(endpoint, timeout=1.0):
                return
        except OSError as error:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"the Mooncake master at {address} did not accept connections within "
                    f"{MASTER_WAIT_S:g} s: {error}"
                ) from error
        time.sleep(MASTER_RETRY_S)


def _split_address(address: str) -> tuple[str, int] | None:
    host, _, port = address.rpartition(":")
    return (host.strip("[]"), int(port)) if host and port.isdigit() else None

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Initialize the default PyTorch process group for TRT-LLM workers."""

from __future__ import annotations

import contextlib
import ctypes
import ipaddress
import os
import socket
import sys
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

import psutil
import torch
import torch.distributed as dist
from torch.distributed.constants import default_pg_timeout

from tensorrt_llm.bindings import set_nccl_env_defaults
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from mpi4py import MPI

__all__ = [
    "init_torch_distributed",
    "model_streamer_torch_distributed",
    "ensure_cutedsl_torch_distributed",
    "ensure_deepgemm_torch_distributed",
    "ensure_lamport_torch_distributed",
    "moe_ep_process_group",
    "resolve_gloo_socket_ifname_address",
]


def _resolve_hostname_address() -> str:
    """Resolve the local hostname to an IPv4 address, falling back to loopback."""
    try:
        return socket.gethostbyname(socket.gethostname())
    except OSError:
        return "127.0.0.1"


_IFF_RUNNING = 0x40
_NCCL_MAX_IFS = 16


class _SockAddr(ctypes.Structure):
    _fields_ = [("sa_family", ctypes.c_ushort), ("sa_data", ctypes.c_ubyte * 14)]


class _IfAddrs(ctypes.Structure):
    pass


_IfAddrs._fields_ = [
    ("ifa_next", ctypes.POINTER(_IfAddrs)),
    ("ifa_name", ctypes.c_char_p),
    ("ifa_flags", ctypes.c_uint),
    ("ifa_addr", ctypes.POINTER(_SockAddr)),
]


def _ipv4_of_interface(ifname: str) -> str | None:
    """Return the first IPv4 address bound to ``ifname``, or None."""
    try:
        import fcntl
        import struct

        encoded = os.fsencode(ifname)
        if len(encoded) > 15:
            return None
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            packed = fcntl.ioctl(sock.fileno(), 0x8915, struct.pack("256s", encoded))
        return socket.inet_ntoa(packed[20:24])
    except (OSError, UnicodeError):
        return None


def _iter_running_ipv4_interfaces() -> list[tuple[str, str]]:
    """Return ``(ifname, ipv4)`` pairs for running AF_INET records in ``getifaddrs()`` order.

    Decodes raw Linux interface and address-label names (e.g. ``eth0:1``) via
    ``os.fsdecode()`` so non-UTF-8 bytes in unrelated names never abort lookup.
    """
    try:
        libc = ctypes.CDLL(None)
        libc.getifaddrs.argtypes = [ctypes.POINTER(ctypes.POINTER(_IfAddrs))]
        libc.getifaddrs.restype = ctypes.c_int
        libc.freeifaddrs.argtypes = [ctypes.POINTER(_IfAddrs)]
        libc.freeifaddrs.restype = None
    except (AttributeError, OSError):
        return []
    head = ctypes.POINTER(_IfAddrs)()
    if libc.getifaddrs(ctypes.byref(head)) != 0:
        return []
    result: list[tuple[str, str]] = []
    try:
        cur = head
        while cur:
            entry = cur.contents
            if (
                entry.ifa_name
                and (entry.ifa_flags & _IFF_RUNNING)
                and entry.ifa_addr
                and entry.ifa_addr.contents.sa_family == socket.AF_INET
            ):
                addr = socket.inet_ntoa(bytes(entry.ifa_addr.contents.sa_data[2:6]))
                result.append((os.fsdecode(entry.ifa_name), addr))
            cur = entry.ifa_next
    finally:
        libc.freeifaddrs(head)
    return result


def _routable_ipv4_of_interface(ifname: str) -> str | None:
    """Return the bound IPv4 address of ``ifname`` when it is routable unicast, else None."""
    addr = _ipv4_of_interface(ifname)
    if addr is not None and _parse_routable_unicast_ip(addr) is not None:
        return addr
    return None


def resolve_gloo_socket_ifname_address() -> str | None:
    """Return a routable IPv4 address from ``GLOO_SOCKET_IFNAME``, or None.

    Values of at most one OS byte are skipped to match PyTorch ``ProcessGroupGloo``.
    As this TCPStore helper's policy, leading-``^`` lists are skipped because they
    do not name a positive interface to bind (PyTorch Gloo takes comma-separated
    interface names literally).
    """
    raw = os.environ.get("GLOO_SOCKET_IFNAME", "")
    if not raw or raw.startswith("^") or len(os.fsencode(raw)) <= 1:
        return None
    for ifname in raw.split(","):
        if not ifname:
            continue
        addr = _routable_ipv4_of_interface(ifname)
        if addr is not None:
            return addr
    return None


def _pick_nccl_rendezvous_host(
    fallback: Callable[[], str] = _resolve_hostname_address,
) -> str:
    """Pick a routable IPv4 host for an NCCL-only rank-0 TCPStore without mutating env vars.

    Matches NCCL's interface scan (``os/linux.cc``, ``misc/socket.cc``,
    ``misc/utils.cc``): skips IPv4 selection when ``NCCL_SOCKET_FAMILY=AF_INET6``,
    skips values of at most one OS byte, consumes at most one leading ``=`` for
    list-wide exact matching, strips optional ``:port`` qualifiers from selector
    entries while preserving remaining token bytes verbatim, bounds the selector
    to NCCL's 16-entry ``MAX_IFS`` limit,
    scans running ``AF_INET`` address records (including address labels such as
    ``eth0:1``) in kernel ``getifaddrs()`` order while preserving raw Linux name
    bytes via surrogateescape, and stops at the first running record matching
    the positive token list (returning its address if routable unicast, or
    falling back otherwise rather than scanning on to a later interface).
    As this TCPStore helper's policy, leading-``^`` exclusion lists are skipped
    because they do not name a positive interface to bind (NCCL applies exclusions).
    """
    if os.environ.get("NCCL_SOCKET_FAMILY") == "AF_INET6":
        return fallback()
    raw = os.environ.get("NCCL_SOCKET_IFNAME", "")
    if not raw or raw.startswith("^") or len(os.fsencode(raw)) <= 1:
        return fallback()
    exact = raw.startswith("=")
    if exact:
        raw = raw[1:]
    tokens = [name for tok in raw.split(",") if (name := tok.split(":", 1)[0])][:_NCCL_MAX_IFS]
    if not tokens:
        return fallback()
    for name, addr in _iter_running_ipv4_interfaces():
        matched = (
            any(name == tok for tok in tokens)
            if exact
            else any(name.startswith(tok) for tok in tokens)
        )
        if matched:
            return addr if _parse_routable_unicast_ip(addr) is not None else fallback()
    return fallback()


def _pick_rendezvous_host() -> str:
    """Pick a routable IPv4 host for the CuTe DSL rank-0 TCPStore without mutating env vars."""
    for env_key in ("GLOO_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME"):
        raw = os.environ.get(env_key, "").strip()
        # This TCPStore helper skips leading '^' lists (e.g. '^lo,docker0') because
        # they exclude interfaces rather than naming a positive interface to bind.
        if not raw or raw.startswith("^"):
            continue
        for token in raw.split(","):
            ifname = token.strip()
            if not ifname or ifname.startswith("^"):
                continue
            ifname = ifname.lstrip("=")
            if not ifname:
                continue
            addr = _routable_ipv4_of_interface(ifname)
            if addr is not None:
                return addr
    return _resolve_hostname_address()


def _is_loopback_address(addr: str) -> bool:
    """True when ``addr`` is a loopback IP literal or ``localhost``."""
    if addr.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(addr).is_loopback
    except ValueError:
        return False


class _RootStoreRefused(RuntimeError):
    """MPI broadcast the root store refusal before process group initialization."""


def _create_mpi_tcp_store(
    comm: MPI.Comm,
    rank: int,
    world_size: int,
    *,
    tag: str,
    resolve_host: Callable[[], str] = _pick_nccl_rendezvous_host,
    prefer_launcher_addr: bool = False,
    check_multihost_loopback: bool = True,
    honor_use_libuv: bool = False,
    allow_store_refusal: bool = False,
) -> tuple[dist.TCPStore, str, int] | str:
    """Host a fresh OS-assigned TCPStore on rank 0 and share its endpoint over MPI.

    Rank 0 binds the store directly on port 0, eliminating the bind-close-rebind
    race and ensuring each process-group lifetime gets its own store rather than
    reusing a fixed ``MASTER_PORT`` across reused MPI worker pools. The broadcast
    is unconditional. Only an optional caller can receive the broadcast
    error string in place of the store. All other failures propagate.
    """
    store = None
    payload = None
    store_kwargs: dict[str, bool] = {}
    if honor_use_libuv and os.environ.get("USE_LIBUV", "1") != "1":
        store_kwargs["use_libuv"] = False
    if rank == 0:
        try:
            launcher_endpoint = (
                _select_root_launcher_endpoint(world_size) if prefer_launcher_addr else None
            )
            addr = launcher_endpoint[0] if launcher_endpoint is not None else resolve_host()
            launcher_port = launcher_endpoint[1] if launcher_endpoint is not None else None
            loopback = _is_loopback_address(addr)
            store = dist.TCPStore(
                addr,
                0,
                world_size,
                is_master=True,
                timeout=default_pg_timeout,
                wait_for_workers=False,
                **store_kwargs,
            )
            payload = (
                (addr, store.port, loopback, launcher_port, None)
                if prefer_launcher_addr
                else (addr, store.port, loopback, None)
            )
        except Exception as err:
            try:
                reason = repr(err)
                payload = (
                    (None, None, False, None, reason)
                    if prefer_launcher_addr
                    else (None, None, False, reason)
                )
            except Exception:  # noqa: BLE001 - the broadcast must survive a formatting failure
                payload = (
                    (None, None, False, None, "store setup failed")
                    if prefer_launcher_addr
                    else (None, None, False, "store setup failed")
                )
    if prefer_launcher_addr:
        host, port, loopback, root_launcher_port, error = comm.bcast(payload, root=0)
    else:
        host, port, loopback, error = comm.bcast(payload, root=0)
        root_launcher_port = None
    if error is not None:
        if allow_store_refusal:
            return error
        raise _RootStoreRefused(
            f"[{tag}] rank 0 could not host the torch.distributed rendezvous store: {error}"
        )
    # Every rank receives the same loopback flag from the broadcast above, so
    # all ranks enter this conditional allgather in lockstep.
    if check_multihost_loopback and loopback:
        hostnames = comm.allgather(socket.gethostname())
        if any(name != hostnames[0] for name in hostnames):
            raise RuntimeError(
                f"[{tag}] rank 0's hostname {hostnames[0]!r} does not resolve to an "
                f"address other hosts can reach (got loopback {host}), so it can only "
                f"serve the torch.distributed rendezvous on loopback, but the MPI "
                f"ranks span several hosts ({sorted(set(hostnames))}). "
                f"Map rank 0's hostname to a routable address."
            )
    if store is None:
        peer_endpoint = (
            _matching_launcher_endpoint(rank, world_size)
            if prefer_launcher_addr and root_launcher_port is not None
            else None
        )
        peer_host = (
            peer_endpoint[0]
            if peer_endpoint is not None and peer_endpoint[1] == root_launcher_port
            else host
        )
        store = dist.TCPStore(
            peer_host,
            port,
            world_size,
            is_master=False,
            timeout=default_pg_timeout,
            **store_kwargs,
        )
        host = peer_host
    return store, host, port


def _parse_launcher_env() -> tuple[str, int, int, int] | None:
    """Parse ``(master_addr, master_port, rank, world_size)`` from launcher env, else None."""
    master_addr = os.environ.get("MASTER_ADDR", "").strip()
    master_port = os.environ.get("MASTER_PORT", "").strip()
    env_rank = os.environ.get("RANK", "").strip()
    env_world = os.environ.get("WORLD_SIZE", "").strip()
    if not (master_addr and master_port and env_rank and env_world):
        return None
    try:
        port = int(master_port)
        parsed_rank = int(env_rank)
        parsed_world = int(env_world)
    except ValueError:
        return None
    if not (0 < port <= 65535 and 0 <= parsed_rank < parsed_world):
        return None
    return master_addr, port, parsed_rank, parsed_world


def _matching_launcher_endpoint(rank: int, world: int) -> tuple[str, int] | None:
    """Return ``(master_addr, master_port)`` when env matches ``(rank, world)``, else None."""
    parsed = _parse_launcher_env()
    if parsed is None:
        return None
    master_addr, port, parsed_rank, parsed_world = parsed
    if parsed_rank != rank or parsed_world != world:
        return None
    return master_addr, port


def _parse_routable_unicast_ip(
    host: str,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """Parse ``host`` into a routable unicast IP object, else None."""
    try:
        ip = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        return None
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if ip.is_loopback or ip.is_unspecified or ip.is_link_local or ip.is_multicast or ip.is_reserved:
        return None
    return ip


def _resolve_verified_local_unicast_addr(addr: str) -> str | None:
    """Resolve ``addr`` to an assigned local routable unicast IP literal, else None."""
    try:
        infos = socket.getaddrinfo(addr, 0, type=socket.SOCK_STREAM)
        if_addrs = psutil.net_if_addrs()
    except (OSError, UnicodeError):
        return None
    local_addrs: set[ipaddress.IPv4Address | ipaddress.IPv6Address] = set()
    for nic_addrs in if_addrs.values():
        for nic_addr in nic_addrs:
            if nic_addr.family not in (socket.AF_INET, socket.AF_INET6):
                continue
            ip = _parse_routable_unicast_ip(nic_addr.address)
            if ip is not None:
                local_addrs.add(ip)
    if not local_addrs:
        return None
    for _family, _socktype, _proto, _canonname, sockaddr in infos:
        host = sockaddr[0]
        if not isinstance(host, str):
            continue
        ip = _parse_routable_unicast_ip(host)
        if ip is not None and ip in local_addrs:
            return str(ip)
    return None


def _select_root_launcher_endpoint(world_size: int) -> tuple[str, int | None] | None:
    """Return ``(addr, peer_match_port)`` for rank 0 when launcher env identifies this root."""
    parsed = _parse_launcher_env()
    if parsed is None:
        return None
    master_addr, port, parsed_rank, parsed_world = parsed
    if parsed_rank != 0:
        return None
    if parsed_world == world_size:
        return master_addr, port
    if 1 < parsed_world < world_size:
        verified_addr = _resolve_verified_local_unicast_addr(master_addr)
        if verified_addr is not None:
            return verified_addr, None
    return None


def init_torch_distributed(
    *,
    backend: str,
    rank: int,
    world_size: int,
    store: dist.Store | None = None,
    init_method: str | None = None,
    device_id: torch.device | None = None,
) -> None:
    """Initialize a worker's default PyTorch process group with its launch settings.

    All participating ranks must call this before using PyTorch collectives.
    The caller decides whether initialization is needed and owns the group's
    lifetime and cleanup. PyTorch handles initialization errors.

    Args:
        backend: PyTorch backend specification, such as ``cuda:nccl,cpu:gloo``.
        rank: Rank in the default group.
        world_size: Number of ranks in the default group.
        store: Launcher-provided rendezvous store, mutually exclusive with init_method.
        init_method: Rendezvous URL; PyTorch defaults to ``env://`` without a store.
        device_id: CUDA device already assigned by the worker, when eager NCCL setup is needed.
    """
    # Pass only the rendezvous arguments that the caller set, so that each
    # caller makes the same init_process_group() call as it would directly.
    rendezvous = {}
    if store is not None:
        rendezvous["store"] = store
    if init_method is not None:
        rendezvous["init_method"] = init_method
    dist.init_process_group(
        backend=backend,
        rank=rank,
        world_size=world_size,
        device_id=device_id,
        **rendezvous,
    )


def ensure_cutedsl_torch_distributed(
    ep_size: int, *, allow_store_refusal: bool = False
) -> str | None:
    """Bootstrap a torch.distributed NCCL WORLD group under the MPI orchestrator.

    The MPI orchestrator (trtllm-bench / mpirun) never calls
    ``init_process_group``, but the symmetric-memory rendezvous needs a
    ProcessGroup; for pure DEP a node-local NCCL WORLD suffices. No-op
    under Ray or single-rank. Failures propagate: a rank that retried
    ``init_process_group`` alone would never rendezvous with its peers.

    Args:
        ep_size: Expert-parallel world size. It must match the MPI world before bootstrap.
        allow_store_refusal: Return the broadcast root store error for an optional caller.
            Return None when the group is ready or bootstrap does not apply.
    """
    if not dist.is_available() or dist.is_initialized():
        return
    from tensorrt_llm._utils import mpi_comm, mpi_rank, mpi_world_size

    try:
        world = mpi_world_size()
        rank = mpi_rank()
    except Exception as e:  # not under MPI either -> leave uninitialized
        logger.debug(
            f"[MegaMoECuteDsl] MPI rank query failed ({e!r}); skipping torch.distributed bootstrap."
        )
        return
    if world <= 1:
        return
    # Check pure DEP BEFORE any collective: under PP/CP hybrids some ranks
    # never construct a MegaMoE module, so the bcast/init below would hang
    # instead of failing loud. Rank-identical inputs -> lockstep raise.
    if world != ep_size:
        raise ValueError(
            f"MegaMoECuteDsl requires pure DEP (MPI WORLD == EP) to "
            f"bootstrap torch.distributed: got MPI world={world}, "
            f"EP={ep_size}."
        )

    # Rank 0 hosts the rendezvous store on a port the OS assigns when the
    # store binds, then broadcasts where it is. Binding the store itself
    # leaves no window between choosing a port and binding it, which
    # drawing a free port first and letting init_process_group bind it
    # later does. MASTER_ADDR / MASTER_PORT are neither read nor written:
    # an MPI worker outlives the LLM that set them (worker shutdown
    # destroys the process group but not the environment), so the next
    # LLM in a reused worker pool would get the previous port. The bcast
    # is unconditional and also carries rank 0's failure, so every rank
    # raises together instead of waiting for a store that never came up.
    comm = mpi_comm()
    result = _create_mpi_tcp_store(
        comm,
        rank,
        world,
        tag="MegaMoECuteDsl",
        resolve_host=_pick_rendezvous_host,
        allow_store_refusal=allow_store_refusal,
    )
    if isinstance(result, str):
        return result
    store, host, port = result
    # The executor already bound this rank's device before the model was
    # built (base_worker: global_mpi_rank() % device_count). Re-deriving it
    # here could pick a different GPU (e.g. a disagg ctx/gen pair sharing a
    # node) and would move only the layers built after this point, so bind
    # NCCL to the current device instead of selecting one.
    device_id = None
    if torch.cuda.is_available():
        device_id = torch.device("cuda", torch.cuda.current_device())
    # An unavailable logger must not prevent one rank from joining WORLD.
    with contextlib.suppress(Exception):
        logger.info(
            f"[MegaMoECuteDsl] torch.distributed not initialized under MPI; "
            f"bootstrapping NCCL WORLD group (rank={rank}/{world}, "
            f"device={device_id}, store={host}:{port}) for the EP rendezvous."
        )
    init_torch_distributed(
        backend="cuda:nccl,cpu:gloo",
        store=store,
        rank=rank,
        world_size=world,
        device_id=device_id,
    )


def ensure_deepgemm_torch_distributed() -> None:
    """Initialize torch.distributed from mpi4py when running under TRT-LLM's MPI executor.

    Safe to call collectively: every MPI rank reaches MegaMoE's
    ``__init__`` synchronously during model build. Rank 0 hosts a fresh
    OS-assigned ``TCPStore`` and broadcasts its endpoint over the configured
    model MPI communicator without mutating ``MASTER_ADDR`` / ``MASTER_PORT``.
    ``device_id`` binds NCCL to the CUDA device the executor already selected.
    """
    if not dist.is_available() or dist.is_initialized():
        return
    from tensorrt_llm._utils import mpi_comm

    comm = mpi_comm()
    rank = comm.Get_rank()
    world_size = comm.Get_size()
    if world_size <= 1:
        return

    store, host, port = _create_mpi_tcp_store(
        comm,
        rank,
        world_size,
        tag="MegaMoE",
        prefer_launcher_addr=True,
        check_multihost_loopback=False,
        honor_use_libuv=True,
    )
    device_id = None
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        device_id = torch.device("cuda", torch.cuda.current_device())
    init_torch_distributed(
        backend="nccl",
        store=store,
        rank=rank,
        world_size=world_size,
        device_id=device_id,
    )
    logger.info(
        f"[MegaMoE] Initialized torch.distributed from mpi4py "
        f"(rank={rank}, device={device_id}, "
        f"world_size={world_size}, master={host}:{port}, backend=nccl)"
    )


def _is_mpi_initialized() -> bool:
    """True when MPI is enabled and initialized (safe to query ``mpi_comm()``)."""
    from tensorrt_llm._utils import ENABLE_MULTI_DEVICE, MPI, mpi_disabled

    return bool(
        ENABLE_MULTI_DEVICE
        and not mpi_disabled()
        and MPI.Is_initialized()
        and not MPI.Is_finalized()
    )


def ensure_lamport_torch_distributed(
    rank: int,
    world: int,
    *,
    resolve_host: Callable[[], str] = _resolve_hostname_address,
) -> None:
    """Bring up the default NCCL process group for Lamport symmetric-memory collectives.

    Three cases, in order:

    * A process group is already initialized: verify it matches ``(rank, world)``
      and reuse it as is.
    * Genuine non-MPI launch (MPI disabled or uninitialized, or configured MPI
      communicator has size 1 while ``world > 1``) with valid matching
      ``MASTER_ADDR``, ``MASTER_PORT``, ``RANK``, and ``WORLD_SIZE``: bring up
      the group from ``env://`` without querying MPI when MPI is disabled or
      uninitialized.
    * Otherwise, verify the configured model MPI communicator matches
      ``(rank, world)`` and host a fresh OS-assigned ``TCPStore`` on rank 0,
      preserving a matching launcher ``MASTER_ADDR`` or a verified local
      unicast ``MASTER_ADDR`` from a multi-node launcher
      (``1 < WORLD_SIZE < world``) when present.

    Args:
        rank: Rank of this worker in the Lamport collective group.
        world: World size of the Lamport collective group.
        resolve_host: Zero-argument callable invoked on rank 0 when
            discovering a rendezvous address; must return an address
            reachable by all participating ranks.
    """
    if dist.is_initialized():
        assert dist.get_world_size() == world and dist.get_rank() == rank, (
            f"the process group is rank {dist.get_rank()} of {dist.get_world_size()}; "
            f"the collective was built for rank {rank} of {world}"
        )
        return

    device_id = torch.device("cuda", torch.cuda.current_device())
    if _is_mpi_initialized():
        from tensorrt_llm._utils import mpi_comm

        comm = mpi_comm()
        use_launcher_env = comm.Get_size() == 1 and world > 1
    else:
        comm = None
        use_launcher_env = True

    if use_launcher_env and _matching_launcher_endpoint(rank, world) is not None:
        init_torch_distributed(
            backend="nccl",
            rank=rank,
            world_size=world,
            device_id=device_id,
        )
        return

    if comm is None:
        raise RuntimeError(
            f"[Lamport] MPI is disabled or uninitialized and the launcher environment "
            f"does not match rank {rank} of {world}."
        )

    if comm.Get_size() != world or comm.Get_rank() != rank:
        raise RuntimeError(
            f"[Lamport] configured MPI communicator is rank {comm.Get_rank()} of "
            f"{comm.Get_size()}, expected rank {rank} of {world}."
        )

    store, _host, _port = _create_mpi_tcp_store(
        comm,
        rank,
        world,
        tag="Lamport",
        resolve_host=lambda: _pick_nccl_rendezvous_host(resolve_host),
        prefer_launcher_addr=True,
        check_multihost_loopback=False,
        honor_use_libuv=True,
    )
    init_torch_distributed(
        backend="nccl",
        store=store,
        rank=rank,
        world_size=world,
        device_id=device_id,
    )


@contextlib.contextmanager
def model_streamer_torch_distributed(rank: int, world_size: int) -> Iterator[None]:
    """Provide a NCCL group for Model Streamer to stream weights.

    Does nothing if world size is 1.

    If there is an existing torch.distributed group, the group must match the
    requested mapping and send CUDA tensors through NCCL, and it stays after this
    context exits.

    If there is no existing group, this context will create a default group
    and destroy it when the context exits. It uses MPI to coordinate group creation
    and avoids using env var MASTER_ADDR/MASTER_PORT so it won't affect other
    distributed functions.

    Args:
        rank: Rank in the TRT-LLM model's MPI world.
        world_size: Number of ranks in that world.

    Raises:
        RuntimeError: If the group or the MPI world does not match ``rank`` and
            ``world_size``, if an existing group does not send CUDA tensors
            through NCCL, or if rank 0 cannot host a rendezvous store that all
            ranks can reach.
    """
    if world_size == 1:
        yield
        return

    created_group = False
    saved_excepthook = sys.excepthook
    if dist.is_initialized():
        if dist.get_rank() != rank or dist.get_world_size() != world_size:
            raise RuntimeError(
                f"Torch distributed group (rank {dist.get_rank()} of {dist.get_world_size()}) "
                f"does not match the TRT-LLM mapping (rank {rank} of {world_size})"
            )
        backends = dict(entry.split(":", 1) for entry in dist.get_backend_config().split(","))
        if backends.get("cuda") != "nccl":
            raise RuntimeError(
                f"Model Streamer distributed streaming only works with nccl, but got {backends}"
            )
    else:
        from tensorrt_llm._utils import mpi_comm, mpi_rank, mpi_world_size

        if mpi_rank() != rank or mpi_world_size() != world_size:
            raise RuntimeError(
                f"MPI world (rank {mpi_rank()} of {mpi_world_size()}) "
                f"does not match the TRT-LLM mapping (rank {rank} of {world_size})"
            )
        store, _, _ = _create_mpi_tcp_store(mpi_comm(), rank, world_size, tag="Model Streamer")
        # Before initializing ``torch.distributed``, we need to set up required NCCL env var defaults:
        set_nccl_env_defaults()
        # Model Streamer sends only CUDA tensors between ranks.
        init_torch_distributed(backend="nccl", rank=rank, world_size=world_size, store=store)
        created_group = True
    try:
        yield
    finally:
        if created_group:
            dist.destroy_process_group()
            # init_process_group() replaces sys.excepthook to add the rank to
            # tracebacks, and destroy_process_group() keeps that hook.
            sys.excepthook = saved_excepthook


def moe_ep_process_group(mapping) -> dist.ProcessGroup:
    """Return ``mapping``'s MoE expert-parallel ProcessGroup.

    Returns an already-configured subgroup directly when torch.distributed is
    initialized; otherwise bootstraps pure-EP MPI WORLD via
    :func:`ensure_cutedsl_torch_distributed` (which rejects non-EP subsets before
    entering any collective).
    """
    if not dist.is_available():
        raise RuntimeError(
            f"the MoE expert-parallel group needs torch.distributed for {mapping.moe_ep_size} ranks"
        )
    if not dist.is_initialized():
        ensure_cutedsl_torch_distributed(mapping.moe_ep_size)
    if not dist.is_initialized():
        raise RuntimeError(
            "the MoE expert-parallel group needs torch.distributed (mpirun or Ray) for "
            f"{mapping.moe_ep_size} ranks"
        )
    try:
        pg = mapping.moe_ep_group_pg
    except (NotImplementedError, AttributeError):
        pg = None
    if pg is not None:
        return pg
    if mapping.moe_ep_size == dist.get_world_size():
        return dist.group.WORLD
    raise RuntimeError(
        f"no process group for the MoE expert-parallel group: the mapping has none and EP "
        f"({mapping.moe_ep_size}) is a strict subset of the world ({dist.get_world_size()})"
    )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Initialize the default PyTorch process group for TRT-LLM workers."""

from __future__ import annotations

import ipaddress
import os
import secrets
import socket
import threading
import time
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch.distributed.constants import default_pg_timeout

from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from mpi4py import MPI

__all__ = [
    "init_torch_distributed",
    "ensure_cutedsl_torch_distributed",
    "ensure_deepgemm_torch_distributed",
]

_PROBE_TIMEOUT_S = 1.0
_PROBE_TOKEN_BYTES = 16


def _resolve_hostname_address() -> str:
    """Resolve the local hostname to an IPv4 address, falling back to loopback."""
    try:
        return socket.gethostbyname(socket.gethostname())
    except OSError:
        return "127.0.0.1"


def _resolve_loopback_ip(addr: str) -> str | None:
    """Return the loopback IP literal for ``addr`` if it is loopback, else None."""
    if addr.lower() == "localhost":
        return "127.0.0.1"
    try:
        parsed = ipaddress.ip_address(addr)
        return str(parsed) if parsed.is_loopback else None
    except ValueError:
        pass
    try:
        resolved = socket.gethostbyname(addr)
        parsed = ipaddress.ip_address(resolved)
        return str(parsed) if parsed.is_loopback else None
    except (OSError, ValueError):
        return None


def _is_loopback_address(addr: str) -> bool:
    """True when ``addr`` is ``localhost``, a loopback IP, or resolves to loopback."""
    return _resolve_loopback_ip(addr) is not None


def _normalize_routable_ip(raw_addr: str) -> str | None:
    """Return a normalized IP literal suitable for cross-host TCP rendezvous, or None."""
    if not raw_addr or "%" in raw_addr:
        return None
    try:
        parsed = ipaddress.ip_address(raw_addr)
    except ValueError:
        return None
    if parsed.is_loopback or parsed.is_link_local or parsed.is_unspecified or parsed.is_multicast:
        return None
    return str(parsed)


def _preferred_socket_ifnames() -> list[str]:
    """Return positive interface name prefixes configured via GLOO/NCCL env vars."""
    names: list[str] = []
    for env_var in ("GLOO_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME"):
        raw = os.environ.get(env_var, "").strip()
        if not raw or raw.startswith("^"):
            continue
        for entry in raw.split(","):
            cleaned = entry.strip().lstrip("=")
            if cleaned and not cleaned.startswith("^") and cleaned not in names:
                names.append(cleaned)
    return names


def _default_route_ip() -> str | None:
    """Ask the OS routing table for the default outbound IPv4 source address."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("10.255.255.255", 1))
            return _normalize_routable_ip(probe.getsockname()[0])
    except OSError:
        return None


def _collect_candidate_addresses() -> list[str]:
    """Collect ordered non-loopback local IP addresses on UP network interfaces."""
    preferred_ifnames = _preferred_socket_ifnames()
    preferred_v4: list[str] = []
    preferred_v6: list[str] = []
    other_v4: list[str] = []
    other_v6: list[str] = []

    try:
        import psutil

        if_addrs = psutil.net_if_addrs()
        try:
            if_stats = psutil.net_if_stats()
        except OSError:
            if_stats = {}
        for iface, entries in if_addrs.items():
            stat = if_stats.get(iface)
            if stat is not None and not stat.isup:
                continue
            is_preferred = any(
                iface == prefix or iface.startswith(prefix) for prefix in preferred_ifnames
            )
            for entry in entries:
                if entry.family not in (socket.AF_INET, socket.AF_INET6):
                    continue
                normalized = _normalize_routable_ip(entry.address)
                if normalized is None:
                    continue
                if entry.family == socket.AF_INET:
                    (preferred_v4 if is_preferred else other_v4).append(normalized)
                else:
                    (preferred_v6 if is_preferred else other_v6).append(normalized)
    except (ImportError, OSError):
        pass

    ordered: list[str] = []
    ordered.extend(preferred_v4)
    route_ip = _default_route_ip()
    if route_ip is not None:
        ordered.append(route_ip)
    ordered.extend(other_v4)
    ordered.extend(preferred_v6)
    ordered.extend(other_v6)
    return list(dict.fromkeys(ordered))


def _is_valid_gloo_ifname(ifname: str) -> bool:
    """True when ``ifname`` is > 1 byte, matching ``ProcessGroupGloo``'s ``std::string::size() > 1``."""
    return len(os.fsencode(ifname)) > 1


def _has_effective_gloo_ifname() -> bool:
    """True when ``GLOO_SOCKET_IFNAME`` is set to a value ``ProcessGroupGloo`` honors."""
    return _is_valid_gloo_ifname(os.environ.get("GLOO_SOCKET_IFNAME", ""))


def _gloo_ifname_for_ip(ip_addr: str) -> str | None:
    """Return an UP interface that Gloo will unambiguously bind to ``ip_addr``.

    PyTorch's ``ProcessGroupGloo`` ignores ``GLOO_SOCKET_IFNAME`` values of
    byte length <= 1, and Gloo's TCP transport (``gloo/transport/tcp/device.cc``)
    binds the first ``AF_INET`` or ``AF_INET6`` entry returned by ``getifaddrs``
    for the named interface. Because ``psutil.net_if_addrs()`` stably sorts
    entries by address family, native ``getifaddrs`` order is preserved when an
    interface carries only one IP family (so its first address is known), while
    mixed-family interfaces are ambiguous and rejected.
    """
    try:
        target = ipaddress.ip_address(ip_addr.split("%", 1)[0])
    except ValueError:
        return None
    try:
        import psutil

        if_addrs = psutil.net_if_addrs()
        try:
            if_stats = psutil.net_if_stats()
        except OSError:
            if_stats = {}
        for iface, entries in if_addrs.items():
            if not _is_valid_gloo_ifname(iface):
                continue
            stat = if_stats.get(iface)
            if stat is not None and not stat.isup:
                continue
            ip_entries = [
                entry for entry in entries if entry.family in (socket.AF_INET, socket.AF_INET6)
            ]
            if not ip_entries or len({entry.family for entry in ip_entries}) > 1:
                continue
            try:
                first_addr = ipaddress.ip_address(ip_entries[0].address.split("%", 1)[0])
            except ValueError:
                continue
            if first_addr == target:
                return iface
    except (ImportError, OSError):
        return None
    return None


def _route_source_ip(remote_host: str, remote_port: int) -> str | None:
    """Return the local source IP the kernel routes to ``(remote_host, remote_port)``."""
    try:
        infos = socket.getaddrinfo(remote_host, remote_port, type=socket.SOCK_DGRAM)
    except OSError:
        return None
    for family, _socktype, _proto, _canonname, sockaddr in infos:
        try:
            with socket.socket(family, socket.SOCK_DGRAM) as probe:
                probe.connect(sockaddr)
                return probe.getsockname()[0]
        except OSError:
            continue
    return None


def _open_wildcard_listener(backlog: int) -> tuple[socket.socket, int]:
    """Bind one OS-assigned dual-stack wildcard TCP listening socket (IPv4 fallback)."""
    try:
        sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        try:
            sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
            sock.bind(("::", 0))
            sock.listen(max(128, backlog))
            return sock, sock.getsockname()[1]
        except OSError:
            sock.close()
    except OSError:
        pass
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("0.0.0.0", 0))
        sock.listen(max(128, backlog))
        return sock, sock.getsockname()[1]
    except OSError:
        sock.close()
        raise


def _recv_exact(conn: socket.socket, nbytes: int, deadline: float) -> bytes | None:
    """Read exactly ``nbytes`` from ``conn`` before ``deadline``, or return None."""
    buf = bytearray()
    while len(buf) < nbytes:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        conn.settimeout(remaining)
        chunk = conn.recv(nbytes - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _probe_endpoint(
    addr: str,
    port: int,
    token: bytes,
    timeout_s: float = _PROBE_TIMEOUT_S,
) -> str | None:
    """Verify ``(addr, port)`` serves ``token`` within ``timeout_s`` and return local source IP."""
    deadline = time.monotonic() + timeout_s
    try:
        with socket.create_connection((addr, port), timeout=timeout_s) as conn:
            local_ip = conn.getsockname()[0]
            received = _recv_exact(conn, len(token), deadline)
            if received == token:
                return local_ip
    except OSError:
        return None
    return None


class _TokenProbeServer:
    """Single owner of the wildcard probe listener and its token acceptor thread."""

    def __init__(self, backlog: int, token: bytes) -> None:
        self._token = token
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._exited = False
        self._close_on_exit = False
        listener, self.port = _open_wildcard_listener(backlog=backlog)
        self._listener: socket.socket | None = listener
        self._listener.settimeout(0.05)
        self._thread: threading.Thread | None = threading.Thread(
            target=self._serve,
            args=(listener,),
            name="trtllm-dist-probe",
            daemon=True,
        )
        try:
            self._thread.start()
        except BaseException:
            self._thread = None
            self._exited = True
            self.close()
            raise

    def _serve(self, listener: socket.socket) -> None:
        try:
            while not self._stop.is_set():
                try:
                    conn, _ = listener.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                try:
                    conn.settimeout(1.0)
                    conn.sendall(self._token)
                except OSError:
                    pass
                finally:
                    conn.close()
        finally:
            with self._lock:
                self._exited = True
                should_close = self._close_on_exit
            if should_close:
                listener.close()

    def _stop_thread(self, timeout_s: float = 2.0) -> bool:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            if self._thread.is_alive():
                return False
            self._thread = None
        return True

    def _retire_listener(self, listener: socket.socket, *, stopped: bool) -> None:
        if stopped:
            listener.close()
            return
        with self._lock:
            if self._exited:
                close_now = True
            else:
                self._close_on_exit = True
                close_now = False
        if close_now:
            listener.close()

    def take_listen_fd(self, timeout_s: float = 2.0) -> tuple[int, tuple[int, int]]:
        """Confirm the acceptor has stopped, then detach and return ``(fd, (st_dev, st_ino))``."""
        if not self._stop_thread(timeout_s=timeout_s):
            self._thread = None
            listener = self._listener
            self._listener = None
            if listener is not None:
                self._retire_listener(listener, stopped=False)
            raise RuntimeError("probe acceptor thread did not stop before TCPStore handoff")
        listener = self._listener
        if listener is None:
            raise RuntimeError("probe listener is already closed")
        listener.setblocking(True)
        stat_res = os.fstat(listener.fileno())
        fd_id = (stat_res.st_dev, stat_res.st_ino)
        fd = listener.detach()
        self._listener = None
        return fd, fd_id

    def close(self) -> None:
        """Stop the acceptor thread and close or retire the listener."""
        stopped = self._stop_thread()
        listener = self._listener
        self._listener = None
        if listener is not None:
            self._retire_listener(listener, stopped=stopped)


def _close_if_same_fd(fd: int, expected_id: tuple[int, int]) -> None:
    """Close ``fd`` only if it still refers to the original open socket inode."""
    try:
        current = os.fstat(fd)
    except OSError:
        return
    if (current.st_dev, current.st_ino) == expected_id:
        try:
            os.close(fd)
        except OSError:
            pass


def _has_matching_launcher_env(rank: int, world: int) -> bool:
    """True when the process environment carries a valid rendezvous for (rank, world)."""
    master_addr = os.environ.get("MASTER_ADDR", "").strip()
    master_port = os.environ.get("MASTER_PORT", "").strip()
    env_rank = os.environ.get("RANK", "").strip()
    env_world = os.environ.get("WORLD_SIZE", "").strip()
    if not (master_addr and master_port and env_rank and env_world):
        return False
    try:
        port = int(master_port)
        parsed_rank = int(env_rank)
        parsed_world = int(env_world)
    except ValueError:
        return False
    return 0 < port <= 65535 and parsed_rank == rank and parsed_world == world


def _select_gloo_interface_collectively(
    comm: MPI.Comm,
    rank: int,
    host: str,
    port: int,
    *,
    tag: str,
) -> str | None:
    """Resolve Gloo's interface when rank 0 is routable, raising collectively if any rank cannot."""
    gloo_ifname: str | None = None
    gloo_err: str | None = None
    if (
        not _has_effective_gloo_ifname()
        and not _is_loopback_address(host)
        and _is_loopback_address(_resolve_hostname_address())
    ):
        source_ip = host if rank == 0 else _route_source_ip(host, port)
        gloo_ifname = _gloo_ifname_for_ip(source_ip) if source_ip is not None else None
        if gloo_ifname is None:
            gloo_err = (
                f"rank {rank} resolves its hostname to loopback but could not "
                f"unambiguously map source IP {source_ip!r} to a Gloo interface"
            )

    failed_count = comm.allreduce(1 if gloo_err is not None else 0)
    if failed_count > 0:
        all_errors = [msg for msg in comm.allgather(gloo_err) if msg]
        detail = "; ".join(all_errors) if all_errors else "unknown Gloo interface error"
        raise RuntimeError(
            f"[{tag}] cannot select an unambiguous non-loopback Gloo interface ({detail}). "
            f"Map each host's hostname to a routable address or set GLOO_SOCKET_IFNAME."
        )
    return gloo_ifname


def _create_mpi_tcp_store(
    comm: MPI.Comm,
    rank: int,
    world_size: int,
    *,
    tag: str,
    prefer_launcher_addr: bool = False,
    require_gloo_ifname: bool = False,
) -> tuple[dist.TCPStore, str, int, str | None]:
    """Host one OS-assigned TCPStore on rank 0 and share its reachable endpoint over MPI.

    On the non-loopback fast path, rank 0 binds ``TCPStore`` directly on port 0
    without mutating ``os.environ``. When rank 0's initial address is loopback,
    rank 0 holds one OS-assigned wildcard listening socket, serves a random
    token while peers check IP-literal candidates with a bounded socket timeout,
    stops as soon as all ranks agree on a candidate (including unambiguous Gloo
    eligibility when ``require_gloo_ifname`` is True), and hands that same held
    listening fd directly to ``dist.TCPStore(..., master_listen_fd=fd)`` on the
    exact verified port.
    """
    store: dist.TCPStore | None = None
    probe_server: _TokenProbeServer | None = None
    payload = None

    if rank == 0:
        try:
            launcher_addr = (
                os.environ["MASTER_ADDR"].strip()
                if prefer_launcher_addr and _has_matching_launcher_env(rank, world_size)
                else None
            )
            addr = launcher_addr if launcher_addr is not None else _resolve_hostname_address()
            loopback_ip = _resolve_loopback_ip(addr)
            if loopback_ip is not None:
                token = secrets.token_bytes(_PROBE_TOKEN_BYTES)
                probe_server = _TokenProbeServer(backlog=world_size, token=token)
                candidates = list(dict.fromkeys([loopback_ip, *_collect_candidate_addresses()]))
                payload = (addr, probe_server.port, (candidates, token), None)
            else:
                store = dist.TCPStore(
                    addr,
                    0,
                    world_size,
                    is_master=True,
                    timeout=default_pg_timeout,
                    wait_for_workers=False,
                )
                payload = (addr, store.port, False, None)
        except Exception as err:
            if probe_server is not None:
                probe_server.close()
                probe_server = None
            payload = (None, None, False, repr(err))

    try:
        host, port, probe, error = comm.bcast(payload, root=0)
        if error is not None:
            raise RuntimeError(
                f"[{tag}] rank 0 could not host the torch.distributed rendezvous store: {error}"
            )

        gloo_ifname: str | None = None
        if probe:
            candidates, token = probe
            needs_gloo_override = (
                require_gloo_ifname
                and not _has_effective_gloo_ifname()
                and _is_loopback_address(_resolve_hostname_address())
            )
            selected_addr: str | None = None
            selected_gloo_ifname: str | None = None
            gloo_ifname_rejected = False

            for candidate in candidates:
                if rank == 0:
                    cand_local_ip: str | None = candidate
                else:
                    cand_local_ip = _probe_endpoint(candidate, port, token)
                cand_ok = cand_local_ip is not None
                cand_gloo_ifname: str | None = None
                if cand_ok and needs_gloo_override and not _is_loopback_address(candidate):
                    cand_gloo_ifname = _gloo_ifname_for_ip(cand_local_ip)
                    if cand_gloo_ifname is None:
                        cand_ok = False
                        gloo_ifname_rejected = True

                if all(comm.allgather(cand_ok)):
                    selected_addr = candidate
                    selected_gloo_ifname = cand_gloo_ifname
                    break

            if selected_addr is None:
                gloo_hint = (
                    " or set GLOO_SOCKET_IFNAME to a reachable interface"
                    if require_gloo_ifname or gloo_ifname_rejected
                    else ""
                )
                raise RuntimeError(
                    f"[{tag}] rank 0's rendezvous address {host!r} is loopback and none "
                    f"of rank 0's candidate addresses ({candidates}) provided a reachable "
                    f"torch.distributed rendezvous from all ranks. Map rank 0's hostname "
                    f"to a routable address{gloo_hint}."
                )

            host = selected_addr
            gloo_ifname = selected_gloo_ifname

            handoff_err: str | None = None
            if rank == 0:
                assert probe_server is not None
                handed_fd: tuple[int, tuple[int, int]] | None = None
                try:
                    fd, fd_id = probe_server.take_listen_fd()
                    handed_fd = (fd, fd_id)
                    store = dist.TCPStore(
                        host,
                        port,
                        world_size,
                        is_master=True,
                        timeout=default_pg_timeout,
                        wait_for_workers=False,
                        master_listen_fd=fd,
                    )
                except Exception as err:
                    if handed_fd is not None:
                        _close_if_same_fd(*handed_fd)
                    handoff_err = repr(err)

            handoff_err = comm.bcast(handoff_err, root=0)
            if handoff_err is not None:
                raise RuntimeError(
                    f"[{tag}] rank 0 could not host the torch.distributed rendezvous "
                    f"store: {handoff_err}"
                )
        elif require_gloo_ifname:
            gloo_ifname = _select_gloo_interface_collectively(comm, rank, host, port, tag=tag)
    finally:
        if probe_server is not None:
            probe_server.close()

    if store is None:
        store = dist.TCPStore(host, port, world_size, is_master=False, timeout=default_pg_timeout)
    return store, host, port, gloo_ifname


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


def ensure_cutedsl_torch_distributed(ep_size: int) -> None:
    """Bootstrap a torch.distributed NCCL WORLD group under the MPI orchestrator.

    The MPI orchestrator (trtllm-bench / mpirun) never calls
    ``init_process_group``, but the symmetric-memory rendezvous needs a
    ProcessGroup; for pure DEP a node-local NCCL WORLD suffices. No-op
    under Ray or single-rank. Failures propagate: a rank that retried
    ``init_process_group`` alone would never rendezvous with its peers.

    Args:
        ep_size: Expert-parallel world size; must match the MPI world before bootstrap.
    """
    if not dist.is_available() or dist.is_initialized():
        return
    from tensorrt_llm._utils import mpi_comm, mpi_rank, mpi_world_size

    try:
        world = mpi_world_size()
        rank = mpi_rank()
    except Exception as err:
        logger.debug(
            f"[MegaMoECuteDsl] MPI rank query failed ({err!r}); skipping torch.distributed bootstrap."
        )
        return
    if world <= 1:
        return
    if world != ep_size:
        raise ValueError(
            f"MegaMoECuteDsl requires pure DEP (MPI WORLD == EP) to "
            f"bootstrap torch.distributed: got MPI world={world}, "
            f"EP={ep_size}."
        )

    comm = mpi_comm()
    store, host, port, gloo_ifname = _create_mpi_tcp_store(
        comm,
        rank,
        world,
        tag="MegaMoECuteDsl",
        prefer_launcher_addr=False,
        require_gloo_ifname=True,
    )
    device_id = None
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        device_id = torch.device("cuda", torch.cuda.current_device())
    logger.info(
        f"[MegaMoECuteDsl] torch.distributed not initialized under MPI; "
        f"bootstrapping NCCL WORLD group (rank={rank}/{world}, "
        f"device={device_id}, store={host}:{port}, gloo_ifname={gloo_ifname}) "
        f"for the EP rendezvous."
    )
    prev_gloo_ifname = os.environ.get("GLOO_SOCKET_IFNAME")
    if gloo_ifname is not None:
        os.environ["GLOO_SOCKET_IFNAME"] = gloo_ifname
    try:
        init_torch_distributed(
            backend="cuda:nccl,cpu:gloo",
            store=store,
            rank=rank,
            world_size=world,
            device_id=device_id,
        )
    finally:
        if gloo_ifname is not None:
            if prev_gloo_ifname is None:
                os.environ.pop("GLOO_SOCKET_IFNAME", None)
            else:
                os.environ["GLOO_SOCKET_IFNAME"] = prev_gloo_ifname


def ensure_deepgemm_torch_distributed() -> None:
    """Initialize torch.distributed from mpi4py when running under TRT-LLM's MPI executor.

    Safe to call collectively: every MPI rank reaches MegaMoE's
    ``__init__`` synchronously during model build. Rank 0 hosts a single
    OS-assigned ``TCPStore`` on port 0 and broadcasts its endpoint over TRT-LLM's
    configured MPI communicator (``mpi_comm()``) without mutating ``os.environ``.
    When rank 0's hostname resolves to loopback, rank 0 holds one OS-assigned
    listening socket, peers confirm a reachable candidate on that port, and
    rank 0 hands that same listener fd to ``TCPStore``. ``device_id`` binds NCCL
    to the CUDA device the executor already selected.
    """
    if not dist.is_available() or dist.is_initialized():
        return
    try:
        from tensorrt_llm._utils import mpi_comm, mpi_rank, mpi_world_size
    except ImportError:
        return

    world_size = mpi_world_size()
    rank = mpi_rank()
    if world_size <= 1:
        return

    comm = mpi_comm()
    store, host, port, _gloo_ifname = _create_mpi_tcp_store(
        comm,
        rank,
        world_size,
        tag="MegaMoE",
        prefer_launcher_addr=True,
        require_gloo_ifname=False,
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
        f"(rank={rank}, world_size={world_size}, device={device_id}, "
        f"store={host}:{port}, backend=nccl)"
    )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Authenticated offload session discovery, endpoint policy and process helpers."""

from __future__ import annotations

import ctypes
import hashlib
import hmac
import ipaddress
import json
import math
import os
import secrets
import signal
import socket
import stat
import struct
import sys
import time
from collections.abc import Callable
from typing import Any, NamedTuple, Optional
from urllib.parse import urlparse

import zmq

from tensorrt_llm.logger import logger

from .ipc import HmacVerificationError

OFFLOAD_REMOTE_ZMQ_HWM = 1024
OFFLOAD_GEN_ERROR_FILENAME = ".offnode_gen_error.json"
OFFLOAD_PPW_READY_FILENAME = ".offnode_ppw_ready.json"


class OffloadDerivedKeys(NamedTuple):
    frontend: bytes  # PPW results and heartbeats
    rpc: bytes
    direct_ppw: bytes
    ppw_meta: bytes
    ppw_feedins: tuple[bytes, ...]
    frontend_request: bytes

    def __repr__(self) -> str:
        return "OffloadDerivedKeys(<redacted>)"


def _is_unspecified_host(host: str) -> bool:
    h = host.strip()
    if h in ("", "*"):
        return True
    try:
        return ipaddress.ip_address(h.strip("[]")).is_unspecified
    except ValueError:
        return h == "0"


def _is_explicit_loopback_literal(host: str) -> bool:
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def _reject_json_constant(val: str) -> Any:
    raise ValueError(f"Invalid non-finite JSON constant in manifest: {val!r}")


def _close_zmq(socks: list[zmq.Socket], ctx: zmq.Context, linger: Optional[int] = None) -> None:
    for s in socks:
        try:
            if linger is not None:
                s.setsockopt(zmq.LINGER, linger)
            s.close()
        except Exception:
            pass
    try:
        ctx.term()
    except Exception:
        pass


def arm_parent_death_signal(expected_ppid: int, sig: int = signal.SIGTERM) -> None:
    """Ask the Linux kernel to send ``sig`` if this child's parent coordinator exits."""
    if sys.platform != "linux":
        return
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    pr_set_pdeathsig = 1
    ctypes.set_errno(0)
    rc = libc.prctl(pr_set_pdeathsig, int(sig), 0, 0, 0)
    if rc != 0:
        err = ctypes.get_errno() or 1
        raise OSError(err, f"prctl(PR_SET_PDEATHSIG) failed: {os.strerror(err)}")
    if os.getppid() != expected_ppid:
        os.kill(os.getpid(), sig)


def offload_tcp_keepalive_socket_options() -> dict[int, int]:
    """Return TCP keepalive ZMQ socket options for cross-node offload sockets."""
    opts: dict[int, int] = {}
    for attr, value in (
        ("TCP_KEEPALIVE", 1),
        ("TCP_KEEPALIVE_IDLE", 5),
        ("TCP_KEEPALIVE_INTVL", 2),
        ("TCP_KEEPALIVE_CNT", 3),
    ):
        opt = getattr(zmq, attr, None)
        if isinstance(opt, int):
            opts[opt] = value
    return opts


def poll_zmq_monitor_events(monitor_sock: Optional[zmq.Socket]) -> list[tuple[int, int]]:
    """Drain non-blocking ``(event, value)`` pairs from a ZMQ socket monitor."""
    if monitor_sock is None:
        return []
    events: list[tuple[int, int]] = []
    while True:
        try:
            frames = monitor_sock.recv_multipart(flags=zmq.NOBLOCK)
        except zmq.Again:
            break
        except zmq.ZMQError:
            break
        if not frames or len(frames[0]) < 6:
            continue
        ev_id, val = struct.unpack("=HI", frames[0][:6])
        events.append((int(ev_id), int(val)))
    return events


def probe_tcp_endpoint(ep: str, timeout_s: float = 1.0) -> bool:
    """Return True if a tcp:// or http(s):// endpoint accepts a TCP connection."""
    parsed = urlparse(ep)
    host, port = parsed.hostname, parsed.port
    if not host or port is None:
        return False
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _is_loopback_ipv4(ip: str) -> bool:
    try:
        return ipaddress.ip_address(ip.strip("[]")).is_loopback
    except ValueError:
        return ip.startswith("127.")


def _can_bind_local_ipv4(ip: str) -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind((ip, 0))
            return True
    except OSError:
        return False


def _resolve_host_ipv4_candidates(
    host: str,
    *,
    allow_loopback: bool,
    require_local_bind: bool,
) -> list[str]:
    raw_host = host.strip()
    if not raw_host or _is_unspecified_host(raw_host):
        return []
    if _is_explicit_loopback_literal(raw_host):
        if not allow_loopback:
            return []
        ip = raw_host.strip("[]")
        if ":" in ip:
            ip = "127.0.0.1"
        if require_local_bind and not _can_bind_local_ipv4(ip):
            return []
        return [ip]
    non_lo: list[str] = []
    lo: list[str] = []
    for info in socket.getaddrinfo(raw_host, None, socket.AF_INET):
        ip = str(info[4][0])
        if _is_unspecified_host(ip):
            continue
        if _is_loopback_ipv4(ip):
            if allow_loopback and ip not in lo:
                lo.append(ip)
        elif ip not in non_lo:
            non_lo.append(ip)
    candidates = non_lo + lo
    if require_local_bind:
        return [ip for ip in candidates if _can_bind_local_ipv4(ip)]
    return candidates


def resolve_offload_bind_ip(
    bind_host: Optional[str] = None,
    interface: Optional[str] = None,
    *,
    allow_loopback: bool = True,
    fallback_bind_host: Optional[str] = None,
    require_local_bind: bool = False,
) -> str:
    """Resolve a concrete non-wildcard IPv4 address for offload TCP endpoints.

    Precedence:
    1. Configured network ``interface`` (Linux SIOCGIFADDR).
    2. Explicit working ``bind_host`` (when non-wildcard and permitted).
    3. Locally bindable ``fallback_bind_host`` (e.g. static GEN hostname/IP).
    4. Auto-discovered non-loopback IPv4 address of this host.
    5. Loopback ``127.0.0.1`` only when ``allow_loopback`` is True.
    """
    if interface:
        if sys.platform != "linux":
            raise ValueError(f"Resolving bind interface {interface!r} is only supported on Linux")
        import fcntl

        encoded_if = interface.encode("utf-8")
        if "\x00" in interface or len(encoded_if) > 15:
            raise ValueError(f"Invalid network interface name: {interface!r}")
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            try:
                packed = fcntl.ioctl(s.fileno(), 0x8915, struct.pack("256s", encoded_if))
            except OSError as exc:
                raise ValueError(
                    f"Failed to resolve IPv4 for offload_generation_frontend_bind_interface="
                    f"{interface!r}: {exc}"
                ) from exc
        ip = socket.inet_ntoa(packed[20:24])
        if _is_unspecified_host(ip):
            raise ValueError(
                f"offload_generation_frontend_bind_interface={interface!r} resolved to "
                f"wildcard {ip!r}"
            )
        if _is_loopback_ipv4(ip) and not allow_loopback:
            raise ValueError(
                f"offload_generation_frontend_bind_interface={interface!r} resolved to "
                f"loopback {ip!r}, disallowed for multi-node offload"
            )
        return ip

    raw_host = bind_host.strip() if bind_host else ""
    if raw_host and _is_explicit_loopback_literal(raw_host):
        if not allow_loopback:
            raise ValueError(
                f"Explicit loopback bind_host {raw_host!r} is disallowed for multi-node "
                f"offload; set offload_generation_frontend_bind_interface explicitly."
            )
        return "127.0.0.1"
    if raw_host and not _is_unspecified_host(raw_host):
        try:
            candidates = _resolve_host_ipv4_candidates(
                raw_host,
                allow_loopback=allow_loopback,
                require_local_bind=require_local_bind,
            )
        except OSError as exc:
            if not fallback_bind_host:
                raise ValueError(
                    f"Failed to resolve bind host {raw_host!r}: {exc}; "
                    f"set offload_generation_frontend_bind_interface explicitly."
                ) from exc
            candidates = []
        if candidates:
            return candidates[0]
        if not fallback_bind_host:
            raise ValueError(
                f"Bind host {raw_host!r} did not resolve to a permitted IPv4 address; "
                f"set offload_generation_frontend_bind_interface explicitly."
            )

    raw_fallback = fallback_bind_host.strip() if fallback_bind_host else ""
    if raw_fallback and not _is_unspecified_host(raw_fallback):
        try:
            fb_candidates = _resolve_host_ipv4_candidates(
                raw_fallback,
                allow_loopback=allow_loopback,
                require_local_bind=True,
            )
        except OSError:
            fb_candidates = []
        if fb_candidates:
            return fb_candidates[0]

    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = str(info[4][0])
            if not _is_unspecified_host(ip) and not _is_loopback_ipv4(ip):
                if not require_local_bind or _can_bind_local_ipv4(ip):
                    return ip
    except OSError:
        pass

    for probe in ("10.0.0.1", "172.16.0.1", "192.168.0.1", "1.1.1.1"):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect((probe, 80))
                ip = str(s.getsockname()[0])
                if not _is_unspecified_host(ip) and not _is_loopback_ipv4(ip):
                    if not require_local_bind or _can_bind_local_ipv4(ip):
                        return ip
        except OSError:
            continue

    if not allow_loopback:
        raise RuntimeError(
            "Unable to resolve non-loopback IPv4 address for offload frontend; "
            "set offload_generation_frontend_bind_interface explicitly."
        )
    logger.warning(
        "Offload bind IP fell back to 127.0.0.1; set offload_generation_frontend_bind_interface "
        "for multi-node deployments."
    )
    return "127.0.0.1"


def assert_non_wildcard_tcp_endpoint(ep: str) -> None:
    if not ep.startswith("tcp://"):
        return
    rest = ep[6:]
    if rest.startswith("["):
        if "]:" not in rest:
            raise ValueError(f"Malformed IPv6 TCP bind endpoint: {ep!r}")
        host = rest[1 : rest.index("]:")]
    else:
        if ":" not in rest:
            raise ValueError(f"Malformed TCP bind endpoint (missing port): {ep!r}")
        host, _port = rest.rsplit(":", 1)
    if _is_unspecified_host(host):
        raise ValueError(f"Refusing wildcard TCP bind endpoint: {ep!r}")


def derive_offload_key(auth_key: bytes | str, nonce: str, purpose: str) -> bytes:
    master = auth_key.encode("utf-8") if isinstance(auth_key, str) else bytes(auth_key)
    if not master:
        raise ValueError("auth_key must be non-empty")
    msg = f"trtllm-offload-v1:{nonce}:{purpose}".encode()
    return hmac.new(master, msg, hashlib.sha256).digest()


def derive_offload_keys(auth_key: bytes | str, nonce: str, num_ppw: int) -> OffloadDerivedKeys:
    f = derive_offload_key(auth_key, nonce, "frontend")
    r = derive_offload_key(auth_key, nonce, "rpc")
    d = derive_offload_key(auth_key, nonce, "direct_ppw")
    m = derive_offload_key(auth_key, nonce, "ppw_meta")
    p = tuple(derive_offload_key(auth_key, nonce, f"ppw_feedin:{i}") for i in range(num_ppw))
    request = derive_offload_key(auth_key, nonce, "frontend_request")
    return OffloadDerivedKeys(f, r, d, m, p, request)


def _feedin_secret(feedin_key: bytes, role: str) -> bytes:
    """Derive a CURVE key from the session-specific key for one PPW lane."""
    from zmq.utils import z85

    if not zmq.has("curve"):
        raise RuntimeError("Offloaded PPW feed-in requires ZeroMQ CURVE support")
    return z85.encode(derive_offload_key(feedin_key, "feedin-curve", role))


class OffloadFeedinAuth:
    """Pin the current PPW public key on every connection to a GEN feed-in socket."""

    def __init__(self, feedin_key: bytes) -> None:
        self._key = feedin_key
        self._peer: bytes | None = None

    def allow_epoch(self, epoch: int) -> None:
        self._peer = zmq.curve_public(_feedin_secret(self._key, f"ppw:{epoch}"))

    def callback(self, domain: str, key: bytes) -> bool:
        """Check the Z85 public key from the ZeroMQ authentication protocol."""
        peer = self._peer
        return peer is not None and hmac.compare_digest(peer, key)

    def configure(self, sock: zmq.Socket) -> Callable[[], None]:
        from zmq.auth.thread import ThreadAuthenticator

        sock.curve_secretkey = _feedin_secret(self._key, "gen")
        sock.curve_server = True
        sock.zap_domain = b"ppw"
        # Each queue owns a separate context. Start ZAP before the TCP listener.
        auth = ThreadAuthenticator(sock.context)
        auth.configure_curve_callback(domain="ppw", credentials_provider=self)
        auth.start()
        return auth.stop


def configure_feedin_client(sock: zmq.Socket, feedin_key: bytes, epoch: int) -> None:
    """Pin GEN and authenticate this PPW before the initial connect and all retries."""
    secret = _feedin_secret(feedin_key, f"ppw:{epoch}")
    sock.curve_secretkey = secret
    sock.curve_publickey = zmq.curve_public(secret)
    sock.curve_serverkey = zmq.curve_public(_feedin_secret(feedin_key, "gen"))


def write_private_text(path: str, text: str) -> None:
    tmp, fd = f"{path}.{os.getpid()}.{secrets.token_hex(6)}.tmp", -1
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fd = -1
            os.fchmod(fh.fileno(), 0o600)
            fh.write(text)
        os.replace(tmp, path)
    except Exception:
        if fd >= 0:
            os.close(fd)
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def write_private_json(path: str, payload: Any) -> None:
    write_private_text(path, json.dumps(payload, sort_keys=True))


def _manifest_mac(
    payload: dict[str, Any], auth_key: bytes | str, nonce: str, purpose: str = "manifest"
) -> str:
    doc = {"payload": payload, "session_nonce": nonce}
    body = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
    return hmac.new(derive_offload_key(auth_key, nonce, purpose), body, hashlib.sha256).hexdigest()


def write_signed_manifest(
    path: str,
    payload: dict[str, Any],
    *,
    auth_key: bytes | str,
    session_nonce: str,
    purpose: str = "manifest",
) -> None:
    stamped = dict(payload)
    stamped.setdefault("created_at", time.time())
    mac = _manifest_mac(stamped, auth_key, session_nonce, purpose)
    write_private_json(
        path, {"payload": stamped, "session_nonce": session_nonce, "manifest_mac": mac}
    )


def read_signed_manifest(
    path: str,
    *,
    auth_key: bytes | str,
    expected_deployment_id: Optional[str] = None,
    expected_session_nonce: Optional[str] = None,
    purpose: str = "manifest",
    min_created_at: Optional[float] = None,
) -> tuple[dict[str, Any], str]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Manifest path is not a regular file: {path!r}")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise PermissionError(
                f"Manifest {path!r} is owned by uid {st.st_uid}, expected {os.getuid()}"
            )
    except Exception:
        os.close(fd)
        raise
    with os.fdopen(fd, "r", encoding="utf-8") as fh:
        doc = json.load(fh, parse_constant=_reject_json_constant)
    is_d = isinstance(doc, dict)
    payload = doc.get("payload") if is_d else None
    nonce = doc.get("session_nonce") if is_d else None
    mac = doc.get("manifest_mac") if is_d else None
    if (
        not isinstance(payload, dict)
        or not isinstance(nonce, str)
        or not nonce
        or not isinstance(mac, str)
        or not mac.isascii()
        or len(mac) != 64
    ):
        raise HmacVerificationError("Missing or malformed manifest authentication fields")
    try:
        bytes.fromhex(mac)
    except ValueError as exc:
        raise HmacVerificationError("Malformed manifest HMAC digest") from exc
    if expected_session_nonce is not None and nonce != expected_session_nonce:
        raise ValueError("Manifest session_nonce mismatch")
    if not hmac.compare_digest(_manifest_mac(payload, auth_key, nonce, purpose), mac):
        raise HmacVerificationError("Manifest HMAC verification failed")
    if (
        expected_deployment_id is not None
        and payload.get("deployment_id") != expected_deployment_id
    ):
        raise ValueError("Manifest deployment_id mismatch")
    if min_created_at is not None:
        created_at = payload.get("created_at")
        if (
            isinstance(created_at, bool)
            or not isinstance(created_at, (int, float))
            or not math.isfinite(float(created_at))
            or float(created_at) < min_created_at
        ):
            raise ValueError("Manifest is stale (created_at predates startup)")
    return payload, nonce


def offload_deployment_scope_tag(config_file: str, deployment_id: Optional[str] = None) -> str:
    """Return a stable per-deployment scope tag for offload manifest directories.

    When an explicit ``deployment_id`` is provided it scopes the directory
    directly (supporting aliases that cannot be normalized across mounts).
    Otherwise the config basename within the shared backing directory scopes
    co-located configs without leaking mount-prefix differences across nodes.
    """
    if deployment_id:
        digest = hashlib.sha256(deployment_id.encode("utf-8")).hexdigest()[:16]
        return f"dep_{digest}"
    base = os.path.basename(os.path.abspath(config_file)) or "disagg"
    digest = hashlib.sha256(base.encode("utf-8")).hexdigest()[:16]
    return f"cfg_{digest}"


def write_offload_gen_error(
    offload_dir: str,
    *,
    auth_key: bytes,
    session_nonce: str,
    deployment_id: Optional[str],
    error_msg: str,
) -> Optional[str]:
    """Write a signed GEN session-fatal notification for coordinator-side observers."""
    if not offload_dir or not auth_key or not session_nonce:
        return None
    path = os.path.join(offload_dir, OFFLOAD_GEN_ERROR_FILENAME)
    payload: dict[str, Any] = {
        "error": str(error_msg),
        "created_at": time.time(),
    }
    if deployment_id is not None:
        payload["deployment_id"] = deployment_id
    try:
        write_signed_manifest(
            path,
            payload,
            auth_key=auth_key,
            session_nonce=session_nonce,
            purpose="manifest:gen_error",
        )
        return path
    except OSError as exc:
        logger.warning(f"Failed writing GEN session error manifest {path}: {exc}")
        return None


def read_offload_gen_error(
    offload_dir: str,
    *,
    auth_key: bytes | str,
    expected_session_nonce: str,
    expected_deployment_id: Optional[str] = None,
) -> Optional[str]:
    """Return the signed GEN session-fatal error message if present for this session."""
    if not offload_dir or not auth_key or not expected_session_nonce:
        return None
    path = os.path.join(offload_dir, OFFLOAD_GEN_ERROR_FILENAME)
    if not os.path.exists(path):
        return None
    try:
        payload, _ = read_signed_manifest(
            path,
            auth_key=auth_key,
            expected_deployment_id=expected_deployment_id,
            expected_session_nonce=expected_session_nonce,
            purpose="manifest:gen_error",
        )
    except (OSError, ValueError, HmacVerificationError):
        return None
    err = payload.get("error")
    return str(err) if err else "GEN session terminated with fatal error"


def write_offload_ppw_ready(
    offload_dir: str,
    *,
    auth_key: bytes | str,
    session_nonce: str,
    deployment_id: Optional[str],
    num_ppw: int,
    attach_epoch: Optional[int] = None,
) -> str:
    """Write a signed coordinator-side PPW readiness marker bound to the live GEN session."""
    path = os.path.join(offload_dir, OFFLOAD_PPW_READY_FILENAME)
    payload: dict[str, Any] = {
        "num_ppw": int(num_ppw),
        "coordinator_pid": os.getpid(),
        "created_at": time.time(),
    }
    if attach_epoch is not None:
        payload["attach_epoch"] = attach_epoch
    if deployment_id is not None:
        payload["deployment_id"] = deployment_id
    write_signed_manifest(
        path,
        payload,
        auth_key=auth_key,
        session_nonce=session_nonce,
        purpose="manifest:ppw_ready",
    )
    return path


def read_offload_ppw_ready(
    offload_dir: str,
    *,
    auth_key: bytes | str,
    expected_session_nonce: str,
    expected_deployment_id: Optional[str] = None,
    expected_num_ppw: Optional[int] = None,
    expected_attach_epoch: Optional[int] = None,
) -> bool:
    """Return True iff the coordinator signed a PPW readiness marker for this GEN session."""
    if not offload_dir or not auth_key or not expected_session_nonce:
        return False
    path = os.path.join(offload_dir, OFFLOAD_PPW_READY_FILENAME)
    if not os.path.exists(path):
        return False
    try:
        payload, _ = read_signed_manifest(
            path,
            auth_key=auth_key,
            expected_deployment_id=expected_deployment_id,
            expected_session_nonce=expected_session_nonce,
            purpose="manifest:ppw_ready",
        )
    except (OSError, ValueError, HmacVerificationError):
        return False
    if expected_num_ppw is not None and (
        type(payload.get("num_ppw")) is not int or payload["num_ppw"] != expected_num_ppw
    ):
        return False
    if expected_attach_epoch is not None and (
        type(payload.get("attach_epoch")) is not int
        or payload["attach_epoch"] != expected_attach_epoch
    ):
        return False
    return True


def report_frontend_failure(endpoint: str, frontend_id: int, reason: str) -> None:
    """Notify the local supervisor to stop this frontend and sweep its PPW slots."""
    if not endpoint.startswith("ipc://") or frontend_id <= 0:
        raise RuntimeError(f"Cannot isolate frontend {frontend_id}: {reason}")
    directory = os.path.dirname(endpoint.removeprefix("ipc://"))
    marker = os.path.join(directory, f".unsettled_frontend_{frontend_id}.json")
    write_private_json(marker, {"frontend_id": frontend_id, "reason": reason})

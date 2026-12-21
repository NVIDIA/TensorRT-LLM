# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Security-hardened zero-pickle transport for offloaded generation frontends."""

from __future__ import annotations

import array
import collections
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
import threading
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable, ClassVar, NamedTuple, Optional
from urllib.parse import urlparse

import msgpack
import zmq

from tensorrt_llm.logger import logger

from .ipc import CLOSE_LINGER_MS, HmacVerificationError
from .utils import ErrorResponse, OffloadWorkerConfig, ResponseWrapper, get_metrics_dict

DIRECT_FRAME_MAGIC = 0x44
FRAME_DIRECT_RESPONSES, FRAME_RETIRE_CLIENT_IDS, FRAME_FALLBACK_RESPONSES = 1, 2, 3
_VALID_TYPES = frozenset((1, 2, 3))
OFFLOAD_REMOTE_ZMQ_HWM = 1024
OFFLOAD_GEN_ERROR_FILENAME = ".offnode_gen_error.json"
OFFLOAD_PPW_READY_FILENAME = ".offnode_ppw_ready.json"
_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1
_SCALARS = (
    "is_final",
    "ends_after_context",
    "return_perf_metrics",
    "cached_tokens",
    "per_pos_drafted",
    "per_pos_accepted",
    "spec_dec_totals",
    "ctx_usage",
    "remote_tail_start",
    "time_breakdown_metrics",
    "ctx_computed_tokens",
    "ctx_first_begin",
    "ctx_num_chunks",
)
_PY_ATTRS = (
    "log_probs",
    "cum_log_probs",
    "first_gen_log_probs",
    "context_prompt_logprob_rows",
    "context_prompt_last_logprobs",
    "context_logits",
    "generation_logits",
    "additional_context_outputs",
    "additional_generation_outputs",
)
_ALLOWED_TORCH_DTYPES = frozenset(
    (
        "float16",
        "bfloat16",
        "float32",
        "float64",
        "int8",
        "uint8",
        "int16",
        "int32",
        "int64",
        "bool",
    )
)


class OffloadDerivedKeys(NamedTuple):
    frontend: bytes
    rpc: bytes
    direct_ppw: bytes
    ppw_meta: bytes
    ppw_feedins: tuple[bytes, ...]


@dataclass(slots=True)
class _DirectPyResult:
    mm_embedding_handles: ClassVar[None] = None
    mrope_position_ids_handle: ClassVar[None] = None
    mrope_position_deltas_handle: ClassVar[None] = None

    log_probs: Any = None
    cum_log_probs: Any = None
    first_gen_log_probs: Any = None
    context_prompt_logprob_rows: Any = None
    context_prompt_last_logprobs: Any = None
    context_logits: Any = None
    generation_logits: Any = None
    additional_context_outputs: Any = None
    additional_generation_outputs: Any = None
    mm_embeddings: Any = None
    mrope_position_ids: Any = None
    mrope_position_deltas: Any = None
    encoder_output: Any = None

    @property
    def _context_logits(self) -> Any:
        return self.context_logits

    @_context_logits.setter
    def _context_logits(self, value: Any) -> None:
        self.context_logits = value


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
    return OffloadDerivedKeys(f, r, d, m, p)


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
) -> str:
    """Write a signed coordinator-side PPW readiness marker bound to the live GEN session."""
    path = os.path.join(offload_dir, OFFLOAD_PPW_READY_FILENAME)
    payload: dict[str, Any] = {
        "num_ppw": int(num_ppw),
        "coordinator_pid": os.getpid(),
        "created_at": time.time(),
    }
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
    if expected_num_ppw is not None and payload.get("num_ppw") != int(expected_num_ppw):
        return False
    return True


def pack_direct_frame(frame_type: int, body: Any, hmac_key: bytes) -> bytes:
    if frame_type not in _VALID_TYPES:
        raise ValueError(f"Unknown direct frame type: {frame_type!r}")
    raw = bytes((DIRECT_FRAME_MAGIC, frame_type)) + msgpack.packb(body, use_bin_type=True)
    return raw + hmac.new(hmac_key, raw, hashlib.sha256).digest()


def unpack_direct_frame(raw: bytes, hmac_key: bytes) -> tuple[int, Any]:
    if len(raw) < 34:
        raise HmacVerificationError("Direct postproc frame HMAC verification failed")
    mv = memoryview(raw)
    if not hmac.compare_digest(hmac.new(hmac_key, mv[:-32], hashlib.sha256).digest(), mv[-32:]):
        raise HmacVerificationError("Direct postproc frame HMAC verification failed")
    if raw[0] != DIRECT_FRAME_MAGIC or raw[1] not in _VALID_TYPES:
        raise ValueError(f"Invalid direct frame header: {raw[:2]!r}")
    return int(raw[1]), msgpack.unpackb(mv[2:-32], raw=False, strict_map_key=False)


def build_direct_dereg_fp_msg(client_id: int) -> tuple[str, int]:
    return ("DEREG_FP", int(client_id))


def _compact_host_tensor(val: Any) -> Any:
    if val is None:
        return None
    if hasattr(val, "detach") and hasattr(val, "cpu"):
        t = val.detach().contiguous().cpu()
        if hasattr(t, "untyped_storage") and hasattr(t, "numel") and hasattr(t, "element_size"):
            expected_bytes = int(t.numel()) * int(t.element_size())
            if int(t.untyped_storage().nbytes()) > expected_bytes:
                t = t.clone()
        return t
    if isinstance(val, dict):
        return {k: _compact_host_tensor(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_compact_host_tensor(v) for v in val]
    if isinstance(val, tuple):
        return tuple(_compact_host_tensor(v) for v in val)
    return val


def pack_reg_fp_prompt_ids(prompt_ids: Any) -> Any:
    """Pack eligible int32 prompt token ID lists into a compact byte buffer."""
    if not isinstance(prompt_ids, list) or not prompt_ids:
        return prompt_ids
    for tok in prompt_ids:
        if type(tok) is not int or tok < _INT32_MIN or tok > _INT32_MAX:
            return prompt_ids
    return ("I32", array.array("i", prompt_ids).tobytes())


def unpack_reg_fp_prompt_ids(prompt_ids: Any) -> Any:
    """Restore a packed int32 prompt token ID buffer back to a Python int list."""
    if (
        type(prompt_ids) is tuple
        and len(prompt_ids) == 2
        and prompt_ids[0] == "I32"
        and isinstance(prompt_ids[1], (bytes, bytearray, memoryview))
    ):
        arr = array.array("i")
        arr.frombytes(prompt_ids[1])
        return arr.tolist()
    return prompt_ids


def _validate_mm_spans(
    positions: Any, lengths: Any
) -> tuple[Optional[list[int]], Optional[list[int]]]:
    if (positions is None) != (lengths is None):
        raise ValueError("multimodal_positions and multimodal_lengths must be provided together")
    if positions is None:
        return None, None
    if not isinstance(positions, (list, tuple)) or not isinstance(lengths, (list, tuple)):
        raise ValueError("multimodal_positions and multimodal_lengths must be sequences of ints")
    pos_list: list[int] = []
    len_list: list[int] = []
    for p in positions:
        if type(p) is not int or p < 0:
            raise ValueError("multimodal_positions must be non-negative ints")
        pos_list.append(p)
    for length in lengths:
        if type(length) is not int or length <= 0:
            raise ValueError("multimodal_lengths must be positive ints")
        len_list.append(length)
    if len(pos_list) != len(len_list):
        raise ValueError("multimodal_positions and multimodal_lengths must have the same length")
    return pos_list, len_list


def build_direct_reg_fp_msg(req: Any) -> tuple:
    sp, dp = req.sampling_params, req.disaggregated_params
    if dp is not None and getattr(dp, "request_type", None) == "generation_only":
        base_dp = (
            "GD",
            dp.first_gen_tokens,
            dp.ctx_request_id,
            dp.disagg_request_id,
            getattr(dp, "ctx_dp_rank", None),
            getattr(dp, "ctx_info_endpoint", None),
            getattr(dp, "schedule_style", None),
            getattr(dp, "ctx_usage", None),
            getattr(dp, "remote_tail_start", None),
        )
        fglp = getattr(dp, "first_gen_log_probs", None)
        fgl = getattr(dp, "first_gen_logits", None)
        dt = getattr(dp, "draft_tokens", None)
        mm_pos = getattr(dp, "multimodal_positions", None)
        mm_len = getattr(dp, "multimodal_lengths", None)
        if mm_pos is not None or mm_len is not None:
            mm_pos_v, mm_len_v = _validate_mm_spans(mm_pos, mm_len)
            dp = (
                *base_dp,
                fglp,
                _compact_host_tensor(fgl),
                dt,
                mm_pos_v,
                mm_len_v,
            )
        elif fglp is not None or fgl is not None or dt is not None:
            dp = (*base_dp, fglp, _compact_host_tensor(fgl), dt)
        else:
            dp = base_dp
    has_plp = sp is not None and getattr(sp, "prompt_logprobs", None) is not None
    base = ("REG_FP", req.id, sp, req.postproc_params, dp, req.streaming)
    return (*base, pack_reg_fp_prompt_ids(req.prompt_token_ids)) if has_plp else base


def decode_reg_fp_dp(dp: Any) -> Any:
    if type(dp) is tuple and dp and dp[0] == "GD":
        from ..disaggregated_params import DisaggregatedParams

        mm_pos, mm_len = None, None
        if len(dp) >= 14:
            mm_pos, mm_len = _validate_mm_spans(dp[12], dp[13])
        out = DisaggregatedParams(
            request_type="generation_only",
            first_gen_tokens=dp[1],
            ctx_request_id=dp[2],
            opaque_state=None,
            disagg_request_id=dp[3],
            multimodal_positions=mm_pos,
            multimodal_lengths=mm_len,
        )
        if len(dp) >= 9:
            for attr, val in zip(
                (
                    "ctx_dp_rank",
                    "ctx_info_endpoint",
                    "schedule_style",
                    "ctx_usage",
                    "remote_tail_start",
                ),
                dp[4:9],
            ):
                if val is not None and hasattr(out, attr):
                    setattr(out, attr, val)
        if len(dp) >= 12:
            for attr, val in zip(
                (
                    "first_gen_log_probs",
                    "first_gen_logits",
                    "draft_tokens",
                ),
                dp[9:12],
            ):
                if val is not None and hasattr(out, attr):
                    setattr(out, attr, val)
        return out
    return dp


def _pack_val(v: Any) -> Any:
    if hasattr(v, "detach") and hasattr(v, "cpu"):
        import torch

        c = v.detach().contiguous().cpu()
        dt = str(c.dtype).replace("torch.", "")
        if dt not in _ALLOWED_TORCH_DTYPES:
            raise ValueError(f"Unsupported tensor dtype in direct frame: {dt!r}")
        buf = c.reshape(-1).view(torch.uint8).numpy().tobytes()
        return {"__T__": [dt, list(c.shape), buf]}
    if hasattr(v, "logprob") and hasattr(v, "rank"):
        return {"__L__": [float(v.logprob), v.rank]}
    if isinstance(v, dict):
        return {k: _pack_val(val) for k, val in v.items()}
    return [_pack_val(x) for x in v] if isinstance(v, (list, tuple)) else v


def _unpack_val(v: Any) -> Any:
    if isinstance(v, dict):
        if "__T__" in v:
            import numpy as np
            import torch

            dt, shape, buf = v["__T__"]
            if dt not in _ALLOWED_TORCH_DTYPES:
                raise ValueError(f"Disallowed tensor dtype in direct frame: {dt!r}")
            arr = torch.from_numpy(np.frombuffer(buf, dtype=np.uint8).copy())
            return arr.view(getattr(torch, dt)).reshape(shape)
        if "__L__" in v:
            from .logprobs import Logprob

            return Logprob(logprob=float(v["__L__"][0]), rank=v["__L__"][1])
        return {k: _unpack_val(val) for k, val in v.items()}
    return [_unpack_val(x) for x in v] if isinstance(v, list) else v


def encode_response_item(rid: int, rsp: Any) -> list[Any]:
    raw_rid = getattr(rsp, "request_id", None)
    req_id = int(rid if raw_rid is None else raw_rid)
    if isinstance(rsp, ErrorResponse) or getattr(rsp, "error_msg", None) is not None:
        return [
            "E",
            rsp.client_id,
            str(rsp.error_msg),
            req_id,
            bool(getattr(rsp, "should_abort", False)),
        ]
    res, raw = rsp.result, getattr(rsp.result, "_result", None)
    if isinstance(raw, (bytes, bytearray)):
        tag, payload = "B", bytes(raw)
    else:
        src = raw if raw is not None else res
        frs = [int(getattr(fr, "value", fr)) for fr in getattr(src, "finish_reasons", [])]
        toks = [list(b) for b in getattr(src, "output_token_ids", [[]])]
        seq_i = int(getattr(src, "sequence_index", 0))
        dec_i = int(getattr(src, "decoding_iter", 0))
        is_seq_final = bool(getattr(src, "is_sequence_final", getattr(res, "is_final", False)))
        avg_dt = getattr(src, "avg_decoded_tokens_per_iter", None)
        tag = "D"
        payload = [
            bool(getattr(res, "is_final", False)),
            toks,
            frs,
            seq_i,
            dec_i,
            is_seq_final,
            None if avg_dt is None else float(avg_dt),
        ]
    try:
        py = {a: _pack_val(val) for a in _PY_ATTRS if (val := getattr(res, a, None)) is not None}
    except ValueError as exc:
        should_abort = not bool(getattr(res, "is_final", True))
        return ["E", rsp.client_id, f"Direct response encode failed: {exc}", req_id, should_abort]
    meta = [
        list(v) if a == "spec_dec_totals" and v is not None else v
        for a in _SCALARS
        for v in (getattr(res, a, None),)
    ]
    return ["R", req_id, rsp.client_id, tag, payload, meta, py]


def peek_direct_item_envelope(item: Any) -> Optional[tuple[int, int, bool]]:
    """Extract (client_id, request_id, is_final) from a raw direct item without full decode."""
    if not isinstance(item, (list, tuple)) or not item:
        return None
    try:
        tag = item[0]
        if tag == "E" and len(item) >= 4:
            cid = int(item[1])
            req_id = int(item[3])
            is_final = not bool(item[4]) if len(item) >= 5 else True
            return cid, req_id, is_final
        if tag == "R" and len(item) >= 6 and isinstance(item[5], (list, tuple)) and item[5]:
            req_id = int(item[1])
            cid = int(item[2])
            is_final = bool(item[5][0])
            return cid, req_id, is_final
    except (TypeError, ValueError):
        return None
    return None


def decode_response_item(item: list[Any]) -> tuple[int, Any]:
    if item[0] == "E":
        should_abort = bool(item[4]) if len(item) >= 5 else False
        return int(item[3]), ErrorResponse(
            item[1], item[2], int(item[3]), should_abort=should_abort
        )
    from .._torch.pyexecutor.llm_request import LlmResponse, LlmResult
    from ..bindings import executor as tllm

    _, req_id, cid, tag, payload, meta, py = item
    py_res = _DirectPyResult(**{a: _unpack_val(py[a]) for a in _PY_ATTRS if a in py})
    if tag == "B":
        inner: Any = payload
    else:
        inner = tllm.Result()
        inner.is_final, inner.output_token_ids = bool(payload[0]), payload[1]
        inner.finish_reasons = [tllm.FinishReason(v) for v in payload[2]]
        inner.sequence_index, inner.decoding_iter = int(payload[3]), int(payload[4])
        if len(payload) >= 6:
            inner.is_sequence_final = bool(payload[5])
        if len(payload) >= 7 and payload[6] is not None:
            inner.avg_decoded_tokens_per_iter = float(payload[6])
    tbm = meta[9] if len(meta) > 9 else None
    llm_res = LlmResult(inner, py_res, is_final=bool(meta[0]), time_breakdown_metrics=tbm)  # type: ignore[arg-type]
    for idx, attr in enumerate(_SCALARS[1:], start=1):
        if idx == 9 or idx >= len(meta):
            continue
        v = meta[idx]
        if v is None:
            continue
        setattr(llm_res, attr, tuple(v) if attr == "spec_dec_totals" else v)
    return int(req_id), LlmResponse(request_id=int(req_id), result=llm_res, client_id=cid)


def _clear_prompt_logit_fields(result: Any) -> None:
    if (py_res := getattr(result, "_py_result", None)) is not None:
        for attr in (
            "context_logits",
            "context_prompt_logprob_rows",
            "context_prompt_last_logprobs",
        ):
            if hasattr(py_res, attr):
                setattr(py_res, attr, None)


def wrap_direct_postproc_response(
    rsp: Any,
    sp: Any,
    prompt_ids: Any,
    return_perf: bool,
    scored_seq_indices: Optional[set[int]] = None,
) -> Any:
    """Compute prompt logprobs (reusing BaseWorker logic) and perf metrics in PostprocWorker."""
    lp, res = None, getattr(rsp, "result", None)
    has_ctx = res is not None and (
        getattr(res, "context_logits", None) is not None
        or getattr(res, "context_prompt_logprob_rows", None) is not None
    )
    pids = unpack_reg_fp_prompt_ids(prompt_ids) if prompt_ids is not None else None
    should_score = False
    seq_key: Optional[int] = None
    if sp and pids and getattr(sp, "prompt_logprobs", None) is not None and has_ctx:
        if scored_seq_indices is None:
            should_score = True
        elif getattr(sp, "use_beam_search", False):
            seq_key = 0
            should_score = seq_key not in scored_seq_indices
        else:
            try:
                native = res.get_result() if hasattr(res, "get_result") else res
            except Exception as exc:
                non_final = not bool(getattr(res, "is_final", True))
                return ErrorResponse(
                    rsp.client_id, str(exc), rsp.request_id, should_abort=non_final
                )
            raw_seq_idx = getattr(native, "sequence_index", None)
            if isinstance(raw_seq_idx, int) and not isinstance(raw_seq_idx, bool):
                seq_key = raw_seq_idx
                should_score = seq_key not in scored_seq_indices
    if should_score:
        from .base_worker import _compute_pytorch_prompt_logprobs

        fmt = getattr(sp, "prompt_logprobs_simple_format", False)
        lpp = SimpleNamespace(prompt_logprobs=sp.prompt_logprobs, prompt_logprobs_simple_format=fmt)
        req_ns = SimpleNamespace(prompt_token_ids=pids)
        stub = SimpleNamespace(_logprob_params=lpp, _streaming=False, _generation_request=req_ns)
        try:
            lp = _compute_pytorch_prompt_logprobs(stub, rsp)  # type: ignore[arg-type]
        except Exception as exc:
            non_final = not bool(getattr(res, "is_final", True))
            return ErrorResponse(rsp.client_id, str(exc), rsp.request_id, should_abort=non_final)
        if scored_seq_indices is not None and seq_key is not None:
            scored_seq_indices.add(seq_key)
        _clear_prompt_logit_fields(res)
    elif res is not None and has_ctx:
        # Clear residual context logits on non-prompt-logprobs or follow-up chunks so
        # PostprocWorker._handle_input never rejects unexpected context logits.
        _clear_prompt_logit_fields(res)
    try:
        req_pm = get_metrics_dict(rsp) if return_perf else None
    except Exception as exc:
        non_final = not bool(getattr(res, "is_final", True))
        return ErrorResponse(
            rsp.client_id,
            f"Postprocessing error: {exc}",
            getattr(rsp, "request_id", -1),
            should_abort=non_final,
        )
    return ResponseWrapper(rsp, lp, req_pm) if (lp is not None or req_pm is not None) else rsp


def _estimate_tensor_tree_bytes(obj: Any) -> int:
    if obj is None:
        return 0
    if hasattr(obj, "nbytes"):
        return int(obj.nbytes)
    if isinstance(obj, dict):
        return sum(_estimate_tensor_tree_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_estimate_tensor_tree_bytes(x) for x in obj)
    return 0


def _estimate_mapping_bytes(obj: Any) -> int:
    if obj is None:
        return 0
    if isinstance(obj, dict):
        return 64 + sum(48 + _estimate_mapping_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return 32 + sum(_estimate_mapping_bytes(x) for x in obj)
    if isinstance(obj, (bytes, bytearray, str)):
        return len(obj) + 16
    return 24


def _estimate_batch_bytes(responses: list[tuple[int, Any]]) -> int:
    total = 0
    for _rid, rsp in responses:
        res = getattr(rsp, "result", None)
        if res is None:
            total += 128
            continue
        raw = getattr(res, "_result", None)
        total += len(raw) if isinstance(raw, (bytes, bytearray)) else 256
        for attr in (
            "context_logits",
            "generation_logits",
            "context_prompt_last_logprobs",
            "context_prompt_logprob_rows",
            "additional_context_outputs",
            "additional_generation_outputs",
        ):
            total += _estimate_tensor_tree_bytes(getattr(res, attr, None))
        total += _estimate_mapping_bytes(getattr(res, "time_breakdown_metrics", None))
        lps = getattr(res, "log_probs", None)
        if lps:
            for beam_lps in lps:
                if isinstance(beam_lps, (list, tuple)):
                    for tok_lp in beam_lps:
                        total += 32 * len(tok_lp) if isinstance(tok_lp, dict) else 16
        fg_lps = getattr(res, "first_gen_log_probs", None)
        if fg_lps:
            for tok_lp in fg_lps:
                total += 32 * len(tok_lp) if isinstance(tok_lp, dict) else 16
    return max(total, 64)


class DirectPostprocSender:
    """Bounded, zero-pickle daemon ZMQ PUSH sender for per-ADP direct push and Rank-0 control."""

    def __init__(
        self,
        cfg: OffloadWorkerConfig,
        rank: int,
        *,
        max_queue_size: int = 2048,
        max_queue_bytes: int = 64 << 20,
        enqueue_timeout_s: float = 30.0,
        send_timeout_ms: int = 5000,
        sndhwm: int = 4096,
        wait_timeout_s: float = 60.0,
        on_error: Optional[Callable[[Exception], None]] = None,
        on_retire_client_ids: Optional[Callable[[list[int]], None]] = None,
        rank0_control_addr: Optional[tuple[str, bytes]] = None,
        auto_start: bool = True,
    ) -> None:
        if max_queue_size <= 0 or max_queue_bytes <= 0:
            raise ValueError("max_queue_size and max_queue_bytes must be > 0")
        self._cfg, self._rank = cfg, rank
        self._wait_s, self._send_ms, self._sndhwm = wait_timeout_s, send_timeout_ms, sndhwm
        self._max_q, self._max_b, self._enq_s = max_queue_size, max_queue_bytes, enqueue_timeout_s
        self._on_error, self._on_retire = on_error, on_retire_client_ids
        self._ctrl_addr, self._ctrl_hmac = rank0_control_addr or (None, None)
        self._ppw_addrs: Optional[list[str]] = None
        self._ppw_manifest_sig: Optional[tuple[int, int, int]] = None
        self._last_manifest_check = 0.0
        # Queue carries (is_fallback, responses, est_bytes) so encoding + HMAC run off the GPU thread.
        self._q: collections.deque[tuple[bool, list[tuple[int, Any]], int]] = collections.deque()
        self._q_bytes, self._stop, self._error, self._cv = 0, False, None, threading.Condition()
        self._drain_deadline: Optional[float] = None
        self._abandon_dequeue: bool = False
        self._started: bool = False
        self._thread = threading.Thread(
            target=self._loop, name=f"adp_direct_ppw_r{rank}", daemon=True
        )
        if auto_start:
            self.start()

    def start(self) -> None:
        with self._cv:
            if self._stop:
                raise RuntimeError("DirectPostprocSender is closed")
            if self._started:
                return
            self._started = True
        self._thread.start()

    @property
    def error(self) -> Optional[Exception]:
        return self._error

    def _manifest_sig(self) -> Optional[tuple[int, int, int]]:
        try:
            st = os.stat(self._cfg.direct_ppw_endpoints_file)
            return (st.st_ino, st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _effective_send_deadline(self) -> float:
        live_dl = time.monotonic() + (self._send_ms / 1000.0)
        drain_dl = self._drain_deadline
        return min(live_dl, drain_dl) if drain_dl is not None else live_dl

    def _ensure_ppw_addrs(self) -> list[str]:
        if self._ppw_addrs is not None:
            return self._ppw_addrs
        dl, ep, err_msg, c = time.monotonic() + self._wait_s, None, None, self._cfg
        if self._drain_deadline is not None:
            dl = min(dl, self._drain_deadline)
        attempted = False
        while not attempted or time.monotonic() < dl:
            attempted = True
            if os.path.isfile(c.direct_ppw_endpoints_file):
                try:
                    sig = self._manifest_sig()
                    ep, _ = read_signed_manifest(
                        c.direct_ppw_endpoints_file,
                        auth_key=c.auth_key,
                        expected_deployment_id=c.deployment_id,
                        expected_session_nonce=c.session_nonce,
                        purpose="manifest:direct_ppw",
                    )
                    self._ppw_manifest_sig = sig
                    self._last_manifest_check = time.monotonic()
                    break
                except (OSError, ValueError, HmacVerificationError) as exc:
                    err_msg = f"{type(exc).__name__}: {exc}"
            if self._stop:
                raise RuntimeError(
                    "DirectPostprocSender closed while waiting for PPW manifest"
                    + (f": {err_msg}" if err_msg else "")
                )
            time.sleep(0.05)
        if ep is None or not ep.get("ppw_direct_addrs"):
            raise RuntimeError(
                f"DirectPostprocSender failed loading {c.direct_ppw_endpoints_file}: {err_msg}"
            )
        self._ppw_addrs = list(ep["ppw_direct_addrs"])
        return self._ppw_addrs

    def _maybe_reload_ppw_socks(
        self, ctx: zmq.Context, ppw_socks: list[zmq.Socket], *, force: bool = False
    ) -> tuple[list[zmq.Socket], set[int]]:
        """Reload PPW endpoints when the manifest changes (e.g. coordinator restart).

        Lane count must remain fixed across reload so client_id % num_ppw never
        re-buckets in-flight work. Only lanes whose address changed are closed
        and reconnected so live unchanged lanes keep their sockets.
        """
        now = time.monotonic()
        if not force and now - self._last_manifest_check < 0.5:
            return ppw_socks, set()
        self._last_manifest_check = now
        sig = self._manifest_sig()
        if sig is None or (not force and sig == self._ppw_manifest_sig):
            return ppw_socks, set()
        c = self._cfg
        try:
            ep, _ = read_signed_manifest(
                c.direct_ppw_endpoints_file,
                auth_key=c.auth_key,
                expected_deployment_id=c.deployment_id,
                expected_session_nonce=c.session_nonce,
                purpose="manifest:direct_ppw",
            )
        except (OSError, ValueError, HmacVerificationError):
            return ppw_socks, set()
        new_addrs = list(ep.get("ppw_direct_addrs") or [])
        self._ppw_manifest_sig = sig
        if not new_addrs or new_addrs == self._ppw_addrs:
            return ppw_socks, set()
        old_addrs = self._ppw_addrs
        assert old_addrs is not None
        if len(new_addrs) != len(old_addrs) or len(new_addrs) != len(ppw_socks):
            raise RuntimeError(
                f"DirectPostprocSender manifest lane count changed from "
                f"{len(old_addrs)} to {len(new_addrs)}; fixed lane count required"
            )
        changed = {i for i, (a, b) in enumerate(zip(old_addrs, new_addrs)) if a != b}
        opened: dict[int, zmq.Socket] = {}
        try:
            for i in sorted(changed):
                opened[i] = self._open_push(ctx, new_addrs[i])
        except Exception:
            for s in opened.values():
                s.close(linger=0)
            raise
        new_socks = list(ppw_socks)
        for i, s in opened.items():
            try:
                new_socks[i].close(linger=0)
            except Exception:
                pass
            new_socks[i] = s
        self._ppw_addrs = new_addrs
        logger.info(
            f"[RANK {self._rank}] DirectPostprocSender reconnected "
            f"{len(changed)}/{len(new_socks)} replacement PPW endpoint(s)"
        )
        return new_socks, changed

    def _fail(self, exc: Exception) -> None:
        with self._cv:
            self._error, self._q_bytes = self._error or exc, 0
            self._q.clear()
            on_err = self._on_error
            self._cv.notify_all()
        logger.error(f"[RANK {self._rank}] DirectPostprocSender failed: {exc}")
        if on_err is not None:
            try:
                on_err(exc)
            except Exception:
                pass

    def _open_push(self, ctx: zmq.Context, addr: str) -> zmq.Socket:
        s = ctx.socket(zmq.PUSH)
        try:
            s.setsockopt(zmq.LINGER, CLOSE_LINGER_MS)
            s.setsockopt(zmq.SNDHWM, self._sndhwm)
            s.setsockopt(zmq.SNDTIMEO, self._send_ms)
            # Do not silently queue frames into a disconnected peer and prematurely
            # retire client_ids; raise zmq.Again so reload/reconnect runs instead.
            s.setsockopt(zmq.IMMEDIATE, 1)
            s.connect(addr)
        except Exception:
            s.close(linger=0)
            raise
        return s

    def _open_pushes(self, ctx: zmq.Context, addrs: list[str]) -> list[zmq.Socket]:
        socks: list[zmq.Socket] = []
        try:
            for addr in addrs:
                socks.append(self._open_push(ctx, addr))
        except Exception:
            for s in socks:
                s.close(linger=0)
            raise
        return socks

    def _sock_send_noblock(self, sock: zmq.Socket, frame: bytes) -> None:
        sock.send(frame, flags=zmq.NOBLOCK)

    def _send_bounded(self, sock: zmq.Socket, frame: bytes) -> None:
        try:
            self._sock_send_noblock(sock, frame)
            return
        except zmq.Again:
            pass
        dl = self._effective_send_deadline()
        poller = zmq.Poller()
        poller.register(sock, zmq.POLLOUT)
        while True:
            rem_ms = int((dl - time.monotonic()) * 1000)
            if rem_ms <= 0:
                raise zmq.Again("Resource temporarily unavailable")
            events = dict(poller.poll(timeout=rem_ms))
            if sock in events and (events[sock] & zmq.POLLOUT):
                try:
                    self._sock_send_noblock(sock, frame)
                    return
                except zmq.Again:
                    continue

    def _retire_accepted(
        self, accepted_finished: list[int], ctrl_sock: Optional[zmq.Socket]
    ) -> None:
        if not accepted_finished:
            return
        with self._cv:
            on_retire = self._on_retire
        if on_retire is not None:
            on_retire(accepted_finished)
        elif ctrl_sock is not None and self._ctrl_hmac is not None:
            self._send_bounded(
                ctrl_sock,
                pack_direct_frame(FRAME_RETIRE_CLIENT_IDS, accepted_finished, self._ctrl_hmac),
            )

    def _process_batch(
        self,
        ctx: zmq.Context,
        is_fb: bool,
        responses: list[tuple[int, Any]],
        ppw_socks: list[zmq.Socket],
        ctrl_sock: Optional[zmq.Socket],
    ) -> list[zmq.Socket]:
        if is_fb:
            if ctrl_sock is not None and self._ctrl_hmac is not None:
                body = [encode_response_item(r, s) for r, s in responses]
                frame = pack_direct_frame(FRAME_FALLBACK_RESPONSES, body, self._ctrl_hmac)
                del body
                self._send_bounded(ctrl_sock, frame)
            return ppw_socks

        if not ppw_socks:
            addrs = self._ensure_ppw_addrs()
            ppw_socks = self._open_pushes(ctx, addrs)
        else:
            ppw_socks, _ = self._maybe_reload_ppw_socks(ctx, ppw_socks)

        num_ppw = len(ppw_socks)
        k = self._cfg.direct_ppw_hmac
        buckets: list[Optional[list[list[Any]]]] = [[] for _ in range(num_ppw)]
        lane_finished: dict[int, list[int]] = {}
        for rid, rsp in responses:
            if (cid := getattr(rsp, "client_id", None)) is None:
                continue
            w = cid % num_ppw
            b = buckets[w]
            assert b is not None
            b.append(encode_response_item(rid, rsp))
            is_err = getattr(rsp, "error_msg", None) is not None
            if is_err or getattr(getattr(rsp, "result", None), "is_final", False):
                lane_finished.setdefault(w, []).append(int(cid))
        del responses

        pending_frames: dict[int, bytes] = {}
        for w in range(num_ppw):
            b = buckets[w]
            buckets[w] = None
            if b:
                pending_frames[w] = pack_direct_frame(FRAME_DIRECT_RESPONSES, b, k)
                del b
        del buckets

        accepted_finished: list[int] = []
        try:
            for attempt in range(2):
                # First try non-blocking delivery on every unsent lane so writable
                # lanes proceed without blocking behind a full/stalled lane.
                for w in list(pending_frames):
                    try:
                        self._sock_send_noblock(ppw_socks[w], pending_frames[w])
                        del pending_frames[w]
                        if (fin := lane_finished.pop(w, None)) is not None:
                            accepted_finished.extend(fin)
                    except zmq.Again:
                        pass
                if not pending_frames:
                    break

                # Poll ONLY unsent lanes together under one bounded deadline.
                dl = self._effective_send_deadline()
                while pending_frames:
                    rem_ms = int((dl - time.monotonic()) * 1000)
                    if rem_ms <= 0:
                        break
                    poller = zmq.Poller()
                    sock_to_lane: dict[zmq.Socket, int] = {}
                    for w in pending_frames:
                        s = ppw_socks[w]
                        poller.register(s, zmq.POLLOUT)
                        sock_to_lane[s] = w
                    events = dict(poller.poll(timeout=rem_ms))
                    if not events:
                        break
                    for s, mask in events.items():
                        if not (mask & zmq.POLLOUT):
                            continue
                        w = sock_to_lane[s]
                        frame = pending_frames.get(w)
                        if frame is None:
                            continue
                        try:
                            self._sock_send_noblock(s, frame)
                            del pending_frames[w]
                            if (fin := lane_finished.pop(w, None)) is not None:
                                accepted_finished.extend(fin)
                        except zmq.Again:
                            pass

                if not pending_frames:
                    break
                if attempt == 0:
                    ppw_socks, changed = self._maybe_reload_ppw_socks(ctx, ppw_socks, force=True)
                    if changed & pending_frames.keys():
                        continue
                raise zmq.Again("Resource temporarily unavailable")
        finally:
            # Retire only unambiguous accepted finals once, even on partial failure.
            if accepted_finished:
                try:
                    self._retire_accepted(accepted_finished, ctrl_sock)
                except Exception:
                    if not pending_frames:
                        raise
        return ppw_socks

    def _loop(self) -> None:
        ctx, ppw_socks, ctrl_sock, failed = zmq.Context(), [], None, False
        try:
            if self._ctrl_addr is not None:
                ctrl_sock = self._open_push(ctx, self._ctrl_addr)
            while True:
                with self._cv:
                    while (
                        not self._q
                        and not self._stop
                        and self._error is None
                        and not self._abandon_dequeue
                    ):
                        self._cv.wait()
                    if (
                        self._abandon_dequeue
                        or self._error is not None
                        or (self._stop and not self._q)
                    ):
                        failed = self._error is not None or self._abandon_dequeue
                        return
                    is_fb, responses, est_b = self._q.popleft()
                    self._q_bytes -= est_b
                    self._cv.notify_all()
                ppw_socks = self._process_batch(ctx, is_fb, responses, ppw_socks, ctrl_sock)
                del responses
        except Exception as exc:
            failed = True
            self._fail(RuntimeError(f"DirectPostprocSender send failed: {exc}"))
        finally:
            socks = ppw_socks + ([ctrl_sock] if ctrl_sock else [])
            _close_zmq(socks, ctx, linger=0 if failed else None)

    def _enqueue_batch(self, is_fallback: bool, responses: list[tuple[int, Any]]) -> None:
        est_b = _estimate_batch_bytes(responses)
        dl, terr = time.monotonic() + self._enq_s, None
        with self._cv:
            if not self._started:
                raise RuntimeError("DirectPostprocSender has not been started")
            while self._error is None and not self._stop:
                if len(self._q) < self._max_q and (
                    not self._q or self._q_bytes + est_b <= self._max_b
                ):
                    break
                self._cv.notify_all()
                if (rem := dl - time.monotonic()) <= 0:
                    terr = TimeoutError(
                        f"DirectPostprocSender queue full ({len(self._q)}/{self._max_q}, "
                        f"{self._q_bytes}/{self._max_b}B)"
                    )
                    break
                self._cv.wait(timeout=rem)
            if terr is None:
                if self._error is not None:
                    raise self._error
                if self._stop:
                    raise RuntimeError("DirectPostprocSender is closed")
                self._q.append((is_fallback, responses, est_b))
                self._q_bytes += est_b
                self._cv.notify_all()
        if terr is not None:
            self._fail(terr)
            raise terr

    def send_responses(self, responses: list[tuple[int, Any]]) -> None:
        if responses:
            self._enqueue_batch(False, responses)

    def send_fallback_responses(self, responses: list[tuple[int, Any]]) -> None:
        if responses and self._ctrl_hmac is not None:
            self._enqueue_batch(True, responses)

    def close(self, timeout_s: float = 5.0) -> Optional[Exception]:
        with self._cv:
            self._stop = True
            started = self._started
            if self._drain_deadline is None:
                self._drain_deadline = time.monotonic() + max(0.0, timeout_s)
            self._cv.notify_all()
        if started and self._thread.is_alive():
            self._thread.join(timeout=timeout_s)
        if started and self._thread.is_alive():
            with self._cv:
                self._abandon_dequeue = True
                self._q.clear()
                self._q_bytes = 0
                self._on_error = None
                self._on_retire = None
                self._cv.notify_all()
                err = self._error
            if err is not None:
                return err
            return TimeoutError(
                f"DirectPostprocSender rank {self._rank} did not drain within {timeout_s:.1f}s"
            )
        with self._cv:
            self._on_error = None
            self._on_retire = None
            return self._error


class Rank0DirectControlServer:
    """Rank-0 zero-pickle receiver for peer retirements and launcher fallback responses."""

    def __init__(
        self,
        bind_ip: str,
        *,
        on_retire: Optional[Callable[[list[int]], None]] = None,
        on_fallback: Optional[Callable[[list[tuple[int, Any]]], None]] = None,
        on_fatal: Optional[Callable[[Exception], None]] = None,
    ) -> None:
        endpoint = f"tcp://{bind_ip}:*"
        assert_non_wildcard_tcp_endpoint(endpoint)
        self.hmac_key, self._ctx = os.urandom(32), zmq.Context()
        self._sock: Optional[zmq.Socket] = None
        self._fatal_error: Optional[Exception] = None
        try:
            sock = self._ctx.socket(zmq.PULL)
            self._sock = sock
            sock.setsockopt(zmq.LINGER, 0)
            sock.bind(endpoint)
            self.address: str = sock.getsockopt_string(zmq.LAST_ENDPOINT)
            self._on_retire, self._on_fallback, self._on_fatal = on_retire, on_fallback, on_fatal
            self._stop = threading.Event()
            self._thread = threading.Thread(
                target=self._loop, name="rank0_direct_control", daemon=True
            )
            self._thread.start()
        except Exception:
            _close_zmq([self._sock] if self._sock is not None else [], self._ctx, linger=0)
            self._sock = None
            raise

    @property
    def fatal_error(self) -> Optional[Exception]:
        return self._fatal_error

    def set_handlers(
        self,
        on_retire: Callable[[list[int]], None],
        on_fallback: Callable[[list[tuple[int, Any]]], None],
        *,
        on_fatal: Optional[Callable[[Exception], None]] = None,
    ) -> None:
        self._on_retire, self._on_fallback = on_retire, on_fallback
        if on_fatal is not None:
            self._on_fatal = on_fatal

    def _latch_fatal(self, exc: Exception) -> None:
        if self._fatal_error is None:
            self._fatal_error = exc
        self._stop.set()
        logger.error(f"Rank0DirectControlServer fatal dispatch failure: {exc}")
        if self._on_fatal is not None:
            try:
                self._on_fatal(exc)
            except Exception:
                pass

    def _loop(self) -> None:
        assert self._sock is not None
        poller = zmq.Poller()
        poller.register(self._sock, zmq.POLLIN)
        try:
            while not self._stop.is_set():
                if not poller.poll(timeout=50):
                    continue
                while not self._stop.is_set():
                    try:
                        raw = self._sock.recv(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    try:
                        ftype, body = unpack_direct_frame(raw, self.hmac_key)
                        if ftype == FRAME_RETIRE_CLIENT_IDS:
                            cids = [int(cid) for cid in body]
                            decoded_fb = None
                        elif ftype == FRAME_FALLBACK_RESPONSES:
                            cids = None
                            decoded_fb = []
                            for item in body:
                                try:
                                    decoded_fb.append(decode_response_item(item))
                                except Exception as item_exc:
                                    logger.warning(
                                        f"Rank 0 dropped invalid fallback item: {item_exc}"
                                    )
                        else:
                            continue
                    except Exception as exc:
                        logger.warning(f"Rank 0 dropped invalid control frame: {exc}")
                        continue

                    try:
                        if cids is not None and self._on_retire is not None:
                            self._on_retire(cids)
                        elif decoded_fb and self._on_fallback is not None:
                            self._on_fallback(decoded_fb)
                    except Exception as dispatch_exc:
                        self._latch_fatal(dispatch_exc)
                        return
        finally:
            _close_zmq([self._sock], self._ctx, linger=0)

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Disaggregated handoff state machine and zero-GIL C++ disaggWire bridge for rank-0 serving."""

from __future__ import annotations

import dataclasses
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Literal, Protocol

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.logger import logger

__all__ = [
    "DisaggHandoffConfig",
    "DisaggHandoffManager",
    "HandoffState",
    "release_worker_kv_handoff",
]

HandoffState = Literal[
    "pending_context", "created", "in_transfer", "consumed", "released", "expired"
]

_GRPC_STATUS_OK = 0
_GRPC_STATUS_INVALID_ARGUMENT = 3


class ReleaseKvCallback(Protocol):
    """Callback releasing engine KV cache state for a context-phase handoff."""

    def __call__(self, disagg_request_id: int, *, client_id: int | None = None) -> object: ...


def release_worker_kv_handoff(
    worker: object, disagg_request_id: int, *, client_id: int | None = None
) -> bool:
    """Release KV cache resources for a context-phase handoff on the engine or test double."""
    engine = getattr(worker, "engine", None)
    if client_id is not None and client_id > 0:
        cancel_transfer = getattr(engine, "_cancel_context_transfer", None)
        if callable(cancel_transfer):
            cancel_transfer(int(client_id))
            return True
    transceiver = getattr(engine, "kv_cache_transceiver", None)
    for obj in (worker, engine, transceiver):
        if obj is None:
            continue
        for attr in ("release_handoff", "release_kv_handoff", "cancel_disagg_request"):
            fn = getattr(obj, attr, None)
            if callable(fn):
                fn(int(disagg_request_id))
                return True
    return False


def _release_kv_items(
    fn: ReleaseKvCallback | None, items: Sequence[tuple[int, int]], label: str
) -> None:
    if fn is None:
        return
    for did, cid in items:
        eff_cid = int(cid) if cid > 0 else None
        try:
            if fn(int(did), client_id=eff_cid) is False:
                logger.warning(
                    f"Worker has no KV handoff release hook for disagg_request_id={did} client_id={eff_cid}"
                )
        except Exception as exc:
            logger.warning(f"Failed to release {label} {did}: {exc}")


class _DisaggWireServiceProto(Protocol):
    def sign_handoff_bytes(
        self, handoff_bytes: bytes, key_id: str = ..., secret: bytes = ...
    ) -> bytes: ...
    def verify_and_unpack_handoff_bytes(
        self,
        signed_bytes: bytes,
        hmac_keys: Mapping[str, bytes] = ...,
        require_signature: bool = ...,
        max_handoff_bytes: int = ...,
    ) -> tuple[bool, int, str, str, bytes]: ...
    def sign_rendezvous_ticket_bytes(
        self, ticket_bytes: bytes, key_id: str = ..., secret: bytes = ...
    ) -> bytes: ...
    def verify_rendezvous_ticket_bytes(
        self,
        ticket_bytes: bytes,
        hmac_keys: Mapping[str, bytes] = ...,
        require_signature: bool = ...,
        now_unix_ms: int = ...,
        max_clock_skew_ms: int = ...,
    ) -> tuple[bool, int, str, str]: ...
    def classify_disagg_runtime_error(self, message: str) -> int: ...


def _resolve_and_validate_hmac_config(
    hmac_keys: Mapping[str, bytes],
    signing_key_id: str | None,
    *,
    require_hmac: bool,
    current_signing_key_id: str = "",
) -> tuple[dict[str, bytes], str]:
    """Validate HMAC key mapping and resolve active signing_key_id fail-fast."""
    if not isinstance(hmac_keys, Mapping):
        raise ValueError(f"hmac_keys must be a mapping, got {type(hmac_keys).__name__}")
    cleaned: dict[str, bytes] = {}
    for raw_kid, raw_secret in hmac_keys.items():
        if not isinstance(raw_kid, str) or not raw_kid.strip():
            raise ValueError("HMAC key_id must be a non-empty, non-whitespace string")
        if not isinstance(raw_secret, bytes) or len(raw_secret) == 0:
            raise ValueError(f"HMAC secret for key_id {raw_kid!r} must be non-empty bytes")
        cleaned[raw_kid] = raw_secret

    if signing_key_id is not None and signing_key_id != "":
        if not isinstance(signing_key_id, str) or signing_key_id not in cleaned:
            raise ValueError(
                f"signing_key_id {signing_key_id!r} must refer to a key present in hmac_keys"
            )
        resolved = signing_key_id
    elif current_signing_key_id and current_signing_key_id in cleaned:
        resolved = current_signing_key_id
    else:
        resolved = next(iter(cleaned), "")

    if require_hmac and (not cleaned or not resolved):
        raise ValueError("require_hmac=True requires at least one valid HMAC key in hmac_keys")
    return cleaned, resolved


@dataclasses.dataclass(frozen=True, slots=True)
class DisaggHandoffConfig:
    """Direct rank-0 disaggregated KV handoff config (gen_max_wait_ms applies to streaming gen only)."""

    enabled: bool = False
    instance_id: str = ""
    transfer_backend: str = "NIXL"
    ctx_endpoint: str = ""
    hmac_keys: dict[str, bytes] = dataclasses.field(default_factory=dict, repr=False)
    signing_key_id: str = ""
    require_hmac: bool = False
    handoff_ttl_ms: int = 30_000
    gen_max_wait_ms: int = 0
    max_handoff_bytes: int = 65_536
    phases: tuple[int, ...] = (int(pb.common_pb2.PHASE_AGGREGATED),)

    def __post_init__(self) -> None:
        _resolve_and_validate_hmac_config(
            self.hmac_keys, self.signing_key_id or None, require_hmac=self.require_hmac
        )
        if self.enabled:
            for name, val in (
                ("instance_id", self.instance_id),
                ("transfer_backend", self.transfer_backend),
            ):
                if not isinstance(val, str) or not val.strip():
                    raise ValueError(f"DisaggHandoffConfig.{name} must be non-empty when enabled")


@dataclasses.dataclass(slots=True)
class _HandoffEntry:
    disagg_request_id: int
    ctx_instance_id: str
    session_id: int
    handle: int
    client_id: int
    state: HandoffState
    created_mono_s: float
    expires_mono_s: float
    transfer_release_requested: bool = False


class DisaggHandoffManager:
    """Thread-safe disaggregated KV handoff lifecycle manager and ReleaseHandoffs state machine."""

    def __init__(
        self,
        config: DisaggHandoffConfig | None = None,
        *,
        service_mod: _DisaggWireServiceProto | None = None,
    ) -> None:
        self._config = config if config is not None else DisaggHandoffConfig()
        self._service_mod = service_mod
        self._lock = threading.Lock()
        self._require_hmac: bool = bool(self._config.require_hmac)
        self._hmac_keys, self._signing_key_id = _resolve_and_validate_hmac_config(
            self._config.hmac_keys,
            self._config.signing_key_id or None,
            require_hmac=self._require_hmac,
        )
        self._entries: dict[int, _HandoffEntry] = {}
        self._active_handoffs: int = 0
        self._handle_to_disagg_id: dict[tuple[int, int], int] = {}
        self._tombstones: dict[int, float] = {}
        self._reclaimed_undelivered: dict[tuple[int, int], float] = {}

        # Cumulative DisaggLoadInfo counters.
        self._accepted_aggregated = 0
        self._accepted_context_only = 0
        self._accepted_generation_only = 0
        self._context_done_emitted = 0
        self._expired_handoffs = 0
        self._released_handoffs = 0
        self._released_undelivered_handoffs = 0
        self._pending_cancelled_handoffs = 0
        self._consumed_handoffs = 0
        self._failed_handoffs = 0
        self._gen_watchdog_fired = 0

    @property
    def config(self) -> DisaggHandoffConfig:
        return self._config

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    def _ttl_ms(self, override_ms: int | None = None) -> int:
        if override_ms is not None and override_ms > 0:
            return int(override_ms)
        return max(1, int(self._config.handoff_ttl_ms))

    def _pop_entry_locked(self, did: int) -> _HandoffEntry | None:
        entry = self._entries.pop(did, None)
        if entry is not None:
            self._handle_to_disagg_id.pop((entry.session_id, entry.handle), None)
            if entry.state in ("created", "in_transfer"):
                self._active_handoffs -= 1
        return entry

    def validate_hmac_keys(
        self, hmac_keys: Mapping[str, bytes], *, signing_key_id: str | None = None
    ) -> tuple[dict[str, bytes], str, tuple[str, ...]]:
        """Validate and snapshot candidate HMAC keys without mutating manager state."""
        with self._lock:
            cleaned, resolved = _resolve_and_validate_hmac_config(
                hmac_keys,
                signing_key_id,
                require_hmac=self._require_hmac,
                current_signing_key_id=self._signing_key_id,
            )
        ordered = (
            (resolved, *sorted(k for k in cleaned if k != resolved))
            if resolved in cleaned
            else tuple(sorted(cleaned))
        )
        return cleaned, resolved, ordered

    def update_hmac_keys(
        self, hmac_keys: Mapping[str, bytes], *, signing_key_id: str | None = None
    ) -> None:
        """Thread-safely rotate HMAC keys, validating before mutating state.

        When ``signing_key_id`` is omitted (``None`` or ``""``), the current
        active signing key is preserved if it remains present in ``hmac_keys``.
        Switching the active signing key requires passing ``signing_key_id``
        explicitly.
        """
        with self._lock:
            cleaned, resolved = _resolve_and_validate_hmac_config(
                hmac_keys,
                signing_key_id,
                require_hmac=self._require_hmac,
                current_signing_key_id=self._signing_key_id,
            )
            self._hmac_keys = cleaned
            self._signing_key_id = resolved

    def _resolve_signing_key(self) -> tuple[str, bytes]:
        """Resolve active ``(key_id, secret)`` fail-closed whenever HMAC is configured."""
        with self._lock:
            key_id, require, keys = self._signing_key_id, self._require_hmac, dict(self._hmac_keys)
        if not (require or key_id or keys):
            return "", b""
        if not key_id:
            raise RuntimeError("Disaggregated HMAC signing requires a non-empty signing_key_id")
        secret = keys.get(key_id, b"")
        if not secret:
            raise RuntimeError(f"Disaggregated HMAC signing key_id {key_id!r} is missing or empty")
        return key_id, secret

    def hmac_key_ids(self) -> tuple[str, ...]:
        """Return configured HMAC key IDs with the active signing key first when present."""
        with self._lock:
            sorted_keys = sorted(self._hmac_keys.keys())
            active = self._signing_key_id
            if active and active in self._hmac_keys:
                return (active, *(k for k in sorted_keys if k != active))
            return tuple(sorted_keys)

    def set_client_id(self, disagg_request_id: int, client_id: int) -> None:
        """Bind the worker-assigned ``client_id`` onto an active context handoff entry."""
        if disagg_request_id == 0 or client_id <= 0:
            return
        with self._lock:
            entry = self._entries.get(int(disagg_request_id))
            if entry is not None:
                entry.client_id = int(client_id)

    def active_handoffs_count(self) -> int:
        with self._lock:
            return self._active_handoffs

    def _sweep_tombstones_locked(self, now_mono: float) -> None:
        for did in [k for k, exp in self._tombstones.items() if now_mono >= exp]:
            self._tombstones.pop(did, None)
        for key in [k for k, exp in self._reclaimed_undelivered.items() if now_mono >= exp]:
            self._reclaimed_undelivered.pop(key, None)

    def record_accepted(
        self,
        phase: int,
        *,
        session_id: int = 0,
        handle: int = 0,
        disagg_request_id: int = 0,
        client_id: int = 0,
        now_mono: float | None = None,
    ) -> tuple[bool, int, str]:
        """Record an accepted request phase; rejects duplicate live context disagg_request_id."""
        now = time.monotonic() if now_mono is None else float(now_mono)
        ok_code = int(pb.common_pb2.ERROR_CODE_UNSPECIFIED)
        with self._lock:
            if phase == int(pb.common_pb2.PHASE_AGGREGATED):
                self._accepted_aggregated += 1
            elif phase == int(pb.common_pb2.PHASE_GENERATION_ONLY):
                self._accepted_generation_only += 1
            elif phase == int(pb.common_pb2.PHASE_CONTEXT_ONLY):
                existing = self._entries.get(disagg_request_id) if disagg_request_id else None
                if existing is not None and existing.state in (
                    "pending_context",
                    "created",
                    "in_transfer",
                ):
                    return (
                        False,
                        int(pb.common_pb2.ERROR_CODE_ALREADY_EXISTS),
                        f"disagg_request_id={disagg_request_id} already active on this instance",
                    )
                self._accepted_context_only += 1
                if disagg_request_id:
                    did, sid, hdl = int(disagg_request_id), int(session_id), int(handle)
                    self._entries[did] = _HandoffEntry(
                        disagg_request_id=did,
                        ctx_instance_id=self._config.instance_id,
                        session_id=sid,
                        handle=hdl,
                        client_id=int(client_id),
                        state="pending_context",
                        created_mono_s=now,
                        expires_mono_s=now + (self._ttl_ms() / 1000.0),
                    )
                    if sid > 0:
                        self._handle_to_disagg_id[(sid, hdl)] = did
        return True, ok_code, ""

    def record_gen_watchdog_fired(self, count: int = 1) -> None:
        """Increment the cumulative generation KV-wait watchdog counter."""
        if count <= 0:
            return
        with self._lock:
            self._gen_watchdog_fired += int(count)

    def _has_live_tombstone_locked(self, disagg_request_id: int, now: float) -> bool:
        exp = self._tombstones.get(disagg_request_id)
        if exp is None:
            return False
        if now < exp:
            self._pop_entry_locked(disagg_request_id)
            return True
        self._tombstones.pop(disagg_request_id, None)
        return False

    def check_context_tombstone(
        self, disagg_request_id: int, now_mono: float | None = None
    ) -> bool:
        """Return True if a live ReleaseHandoffs tombstone suppresses CONTEXT_DONE creation."""
        if disagg_request_id == 0:
            return False
        now = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            return self._has_live_tombstone_locked(disagg_request_id, now)

    def mark_context_done(
        self,
        session_id: int,
        handle: int,
        disagg_request_id: int,
        *,
        client_id: int = 0,
        expires_after_ms: int | None = None,
        now_mono: float | None = None,
    ) -> bool:
        """Promote a running context request into CREATED; False if suppressed by tombstone/reclaim."""
        now = time.monotonic() if now_mono is None else float(now_mono)
        ttl_s = self._ttl_ms(expires_after_ms) / 1000.0
        sid, hdl, did, cid = int(session_id), int(handle), int(disagg_request_id), int(client_id)
        with self._lock:
            if self._has_live_tombstone_locked(did, now):
                return False
            if sid > 0:
                recl_exp = self._reclaimed_undelivered.pop((sid, hdl), None)
                if recl_exp is not None and now < recl_exp:
                    self._pop_entry_locked(did)
                    self._handle_to_disagg_id.pop((sid, hdl), None)
                    self._released_undelivered_handoffs += 1
                    return False
            entry = self._entries.get(did)
            if entry is None:
                self._entries[did] = _HandoffEntry(
                    disagg_request_id=did,
                    ctx_instance_id=self._config.instance_id,
                    session_id=sid,
                    handle=hdl,
                    client_id=cid,
                    state="created",
                    created_mono_s=now,
                    expires_mono_s=now + ttl_s,
                )
                self._active_handoffs += 1
            else:
                was_active = entry.state in ("created", "in_transfer")
                entry.state = "created"
                entry.expires_mono_s = now + ttl_s
                if cid > 0:
                    entry.client_id = cid
                if not was_active:
                    self._active_handoffs += 1
            if sid > 0:
                self._handle_to_disagg_id[(sid, hdl)] = did
            self._context_done_emitted += 1
        return True

    def mark_context_failed_or_cancelled(self, session_id: int, handle: int) -> None:
        """Clean up a pending_context entry that terminated without reaching CONTEXT_DONE."""
        with self._lock:
            did = self._handle_to_disagg_id.pop((int(session_id), int(handle)), None)
            if did is not None and (entry := self._entries.get(did)) is not None:
                if entry.state == "pending_context":
                    self._pop_entry_locked(did)

    def mark_in_transfer(self, disagg_request_id: int) -> bool:
        """Transition a CREATED handoff to IN_TRANSFER when rendezvous starts."""
        with self._lock:
            entry = self._entries.get(int(disagg_request_id))
            if entry is None or entry.state != "created":
                return False
            entry.state = "in_transfer"
            return True

    def mark_transfer_done(
        self,
        disagg_request_id: int,
        *,
        success: bool,
        release_kv_fn: ReleaseKvCallback | None = None,
    ) -> None:
        """Complete an IN_TRANSFER handoff; honors deferred release requests without interrupting."""
        did = int(disagg_request_id)
        release_items: list[tuple[int, int]] = []
        with self._lock:
            entry = self._pop_entry_locked(did)
            if entry is None:
                return
            if entry.transfer_release_requested:
                release_items.append((did, entry.client_id))
                self._released_handoffs += 1
            elif success:
                self._consumed_handoffs += 1
            else:
                self._failed_handoffs += 1
                release_items.append((did, entry.client_id))
        _release_kv_items(release_kv_fn, release_items, "KV for handoff after transfer")

    def release_handoffs(
        self,
        request: pb.control_pb2.ReleaseHandoffsRequest,
        *,
        cancel_fn: Callable[[int, int], None] | None = None,
        release_kv_fn: ReleaseKvCallback | None = None,
        now_mono: float | None = None,
    ) -> tuple[int, str, pb.control_pb2.ReleaseHandoffsResponse]:
        """Handle ControlService.ReleaseHandoffs with strict ctx_instance_id check and tombstones."""
        expected_id = self._config.instance_id
        for key in request.items:
            if not key.ctx_instance_id or not expected_id or key.ctx_instance_id != expected_id:
                return (
                    _GRPC_STATUS_INVALID_ARGUMENT,
                    f"HandoffKey.ctx_instance_id {key.ctx_instance_id!r} does not match "
                    f"this instance {expected_id!r}",
                    pb.control_pb2.ReleaseHandoffsResponse(),
                )
        now = time.monotonic() if now_mono is None else float(now_mono)
        ttl_s = self._ttl_ms() / 1000.0
        resp = pb.control_pb2.ReleaseHandoffsResponse()
        cancels: list[tuple[int, int]] = []
        kv_to_release: list[tuple[int, int]] = []
        with self._lock:
            for key in request.items:
                did = int(key.disagg_request_id)
                item = resp.results.add(key=key)
                entry = self._entries.get(did)
                if entry is None:
                    item.status = pb.control_pb2.RELEASE_HANDOFF_STATUS_NOT_FOUND
                elif entry.state == "pending_context":
                    self._tombstones[did] = now + ttl_s
                    self._pop_entry_locked(did)
                    self._pending_cancelled_handoffs += 1
                    if entry.session_id > 0:
                        cancels.append((entry.session_id, entry.handle))
                    item.status = pb.control_pb2.RELEASE_HANDOFF_STATUS_PENDING_CANCELLED
                elif entry.state == "created":
                    self._pop_entry_locked(did)
                    self._released_handoffs += 1
                    kv_to_release.append((did, entry.client_id))
                    item.status = pb.control_pb2.RELEASE_HANDOFF_STATUS_RELEASED
                elif entry.state == "in_transfer":
                    entry.transfer_release_requested = True
                    item.status = pb.control_pb2.RELEASE_HANDOFF_STATUS_IN_TRANSFER
                else:
                    item.status = pb.control_pb2.RELEASE_HANDOFF_STATUS_NOT_FOUND
        if cancel_fn is not None:
            for sid, handle in cancels:
                try:
                    cancel_fn(sid, handle)
                except Exception as exc:
                    logger.warning(f"Failed to cancel pending context ({sid}, {handle}): {exc}")
        _release_kv_items(release_kv_fn, kv_to_release, "KV for handoff")
        return _GRPC_STATUS_OK, "", resp

    def reclaim_undelivered_on_disconnect(
        self,
        session_id: int,
        undelivered_done_handles: Sequence[int],
        *,
        release_kv_fn: ReleaseKvCallback | None = None,
        now_mono: float | None = None,
    ) -> int:
        """Reclaim only handoffs whose CONTEXT_DONE row is still buffered/outbox on disconnect."""
        undelivered_set = {int(h) for h in undelivered_done_handles}
        sid = int(session_id)
        now = time.monotonic() if now_mono is None else float(now_mono)
        ttl_s = self._ttl_ms() / 1000.0
        kv_to_release: list[tuple[int, int]] = []
        with self._lock:
            matched: set[int] = set()
            for key in [k for k in self._handle_to_disagg_id if k[0] == sid]:
                did = self._handle_to_disagg_id.pop(key)
                entry = self._entries.get(did)
                if entry is None:
                    continue
                if entry.state == "pending_context":
                    self._pop_entry_locked(did)
                elif key[1] in undelivered_set and entry.state == "created":
                    matched.add(key[1])
                    self._pop_entry_locked(did)
                    self._released_undelivered_handoffs += 1
                    kv_to_release.append((did, entry.client_id))
                elif key[1] in undelivered_set and entry.state == "in_transfer":
                    matched.add(key[1])
                    entry.transfer_release_requested = True
            for handle in undelivered_set - matched:
                self._reclaimed_undelivered[(sid, handle)] = now + ttl_s
        _release_kv_items(release_kv_fn, kv_to_release, "undelivered handoff")
        return len(kv_to_release)

    def sweep_expired(
        self,
        now_mono: float | None = None,
        *,
        release_kv_fn: ReleaseKvCallback | None = None,
    ) -> int:
        """Expire CREATED handoffs whose TTL elapsed and prune expired tombstones."""
        now = time.monotonic() if now_mono is None else float(now_mono)
        expired_items: list[tuple[int, int]] = []
        with self._lock:
            self._sweep_tombstones_locked(now)
            for did, entry in list(self._entries.items()):
                if entry.state == "created" and now >= entry.expires_mono_s:
                    self._pop_entry_locked(did)
                    self._expired_handoffs += 1
                    expired_items.append((did, entry.client_id))
        _release_kv_items(release_kv_fn, expired_items, "expired handoff")
        return len(expired_items)

    def _require_service_mod(self) -> _DisaggWireServiceProto:
        if self._service_mod is None:
            raise RuntimeError(
                "DisaggHandoffManager requires native _direct_engine_service module for zero-GIL signing"
            )
        return self._service_mod

    def build_signed_handoff(
        self, handoff: pb.disagg_pb2.KvHandoff, *, request_digest: bytes = b""
    ) -> pb.disagg_pb2.SignedHandoff:
        """Fill host-owned KvHandoff fields and build SignedHandoff via C++ disaggWire."""
        svc = self._require_service_mod()
        out = pb.disagg_pb2.KvHandoff()
        out.CopyFrom(handoff)
        if not out.ctx_instance_id and self._config.instance_id:
            out.ctx_instance_id = self._config.instance_id
        if not out.transfer_backend and self._config.transfer_backend:
            out.transfer_backend = self._config.transfer_backend
        if not out.ctx_endpoint and self._config.ctx_endpoint:
            out.ctx_endpoint = self._config.ctx_endpoint
        if out.expires_after_ms == 0:
            out.expires_after_ms = self._ttl_ms()
        if request_digest:
            if len(request_digest) != 32:
                raise ValueError(
                    f"KvHandoff request_digest must be 32 bytes, got {len(request_digest)}"
                )
            if not out.request_digest:
                out.request_digest = request_digest
                out.digest_version = 1
        key_id, secret = self._resolve_signing_key()
        signed = pb.disagg_pb2.SignedHandoff()
        signed.ParseFromString(
            svc.sign_handoff_bytes(out.SerializeToString(), key_id=key_id, secret=secret)
        )
        return signed

    def build_context_done_row_extra(
        self,
        handoff: pb.disagg_pb2.KvHandoff,
        *,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        request_digest: bytes = b"",
    ) -> pb.output_pb2.RowExtra:
        """Build a RowExtra carrying the signed CONTEXT_DONE handoff and prefill usage."""
        extra_msg = pb.output_pb2.RowExtra(
            handoff=self.build_signed_handoff(handoff, request_digest=request_digest)
        )
        if prompt_tokens > 0 or cached_tokens > 0:
            for target in (extra_msg.final_info.usage, extra_msg.final_info.prefill_usage):
                target.prompt_tokens = int(prompt_tokens)
                target.cached_tokens = int(cached_tokens)
        return extra_msg

    def issue_rendezvous_ticket(
        self,
        *,
        endpoint: str | None = None,
        attention_dp_rank: int | None = None,
        ttl_ms: int | None = None,
        now_unix_ms: int | None = None,
    ) -> pb.disagg_pb2.RendezvousTicket:
        """Issue and HMAC-sign a generation-first RendezvousTicket via C++ disaggWire."""
        svc = self._require_service_mod()
        ticket = pb.disagg_pb2.RendezvousTicket(
            ctx_instance_id=self._config.instance_id,
            transfer_backend=self._config.transfer_backend,
            endpoint=endpoint if endpoint is not None else self._config.ctx_endpoint,
            issued_at_unix_ms=(
                int(now_unix_ms) if now_unix_ms is not None else int(time.time() * 1000)
            ),
            ttl_ms=self._ttl_ms(ttl_ms),
        )
        if attention_dp_rank is not None:
            ticket.attention_dp_rank = int(attention_dp_rank)
        key_id, secret = self._resolve_signing_key()
        out = pb.disagg_pb2.RendezvousTicket()
        out.ParseFromString(
            svc.sign_rendezvous_ticket_bytes(
                ticket.SerializeToString(), key_id=key_id, secret=secret
            )
        )
        return out

    def classify_runtime_error(self, message: str) -> int:
        """Classify a post-admission disagg runtime error string into ErrorCode 106..109."""
        if self._service_mod is not None:
            return int(self._service_mod.classify_disagg_runtime_error(message))
        return int(pb.common_pb2.ERROR_CODE_INTERNAL)

    def to_load_info_proto(self) -> pb.control_pb2.DisaggLoadInfo:
        """Build a typed DisaggLoadInfo snapshot for ControlService.GetLoad."""
        with self._lock:
            return pb.control_pb2.DisaggLoadInfo(
                accepted_aggregated=self._accepted_aggregated,
                accepted_context_only=self._accepted_context_only,
                accepted_generation_only=self._accepted_generation_only,
                context_done_emitted=self._context_done_emitted,
                active_handoffs=self._active_handoffs,
                expired_handoffs=self._expired_handoffs,
                released_handoffs=self._released_handoffs,
                released_undelivered_handoffs=self._released_undelivered_handoffs,
                pending_cancelled_handoffs=self._pending_cancelled_handoffs,
                consumed_handoffs=self._consumed_handoffs,
                failed_handoffs=self._failed_handoffs,
                gen_watchdog_fired=self._gen_watchdog_fired,
            )

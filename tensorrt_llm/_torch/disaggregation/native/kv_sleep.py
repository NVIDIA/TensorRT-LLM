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

"""KV transport lifecycle for workers that opt into memory release."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
import weakref
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import zmq

from tensorrt_llm.logger import logger

from .registration import kv_probe_capacity

if TYPE_CHECKING:
    from ..transceiver import KvCacheTransceiverV2
    from .transfer import Receiver, RxSession, WriteMetaType


class KvTransportSleepAdapter:
    """Fence a resident transceiver and publish restored bindings across its MPI ranks."""

    def __init__(self, transceiver: KvCacheTransceiverV2) -> None:
        self._tx = weakref.proxy(transceiver)
        self._registration_epoch = 0
        self._transport_state: Literal["ready", "prepared", "stopped", "parked", "registering"] = (
            "ready"
        )

    @property
    def rebuild_timeout_s(self) -> float:
        return self._tx.kv_transfer_timeout_ms / 1000.0

    def validate_sleep_ownership(self) -> None:
        if getattr(self._tx, "_fp4_mla_bridge_enabled", False) or getattr(
            self._tx, "_context_first_ownership", False
        ):
            raise NotImplementedError(
                "KV_CACHE sleep cannot retire PACT writers across a KV remap. "
                "Exclude KV_CACHE when using the ownership bridge."
            )

    def _pending_sessions(self) -> bool:
        tx = self._tx
        for rid in list(tx._cancelled_receive_fences):
            if not tx._retire_cancelled_receive_fence(rid):
                return True
        return bool(
            tx._send_sessions
            or tx._recv_sessions
            or tx._wait_reqs
            or tx._cancelled_gen_receives
            or tx._fatal_gen_admissions
            or tx._receive_cancellation_intents
            or tx._pending_rank_info_admissions
            or tx._rank_info_start_failures
            or tx._gen_deferred_receives
        )

    def has_pending_sleep_work(self) -> bool:
        """Progress outstanding writer cancellations during a standby drain."""
        return self._pending_sessions() or self._tx._transfer_worker.has_pending_sleep_work()

    def prepare_sleep(self) -> None:
        """Run with the executor parked, before any irreversible resource release."""
        self.validate_sleep_ownership()
        with self._tx._get_shutdown_lock():
            if self._transport_state != "ready":
                raise RuntimeError(
                    f"KV transport cannot prepare sleep from {self._transport_state}"
                )
            if self._pending_sessions():
                raise RuntimeError("KV transfers or cancellation fences still await retirement")
            self._tx._transfer_worker.prepare_sleep()
            self._transport_state = "prepared"

    def abort_sleep(self) -> None:
        with self._tx._get_shutdown_lock():
            if self._transport_state in ("prepared", "stopped"):
                self._tx._transfer_worker.resume_transfers()
                self._transport_state = "ready"

    def stop_before_kv_unmap(self) -> None:
        with self._tx._get_shutdown_lock():
            if self._transport_state != "prepared":
                raise RuntimeError("KV transport missing PREPARE before unmap")
            self._tx._transfer_worker.stop_for_sleep()
            self._transport_state = "stopped"

    def finish_kv_unmap(self) -> None:
        with self._tx._get_shutdown_lock():
            if self._transport_state != "stopped":
                raise RuntimeError("KV transport must be fenced before deregistration")
            self._tx._transfer_worker.release_after_kv_unmap()
            self._transport_state = "parked"

    def rebuild_after_kv_map(self, *, deadline: float | None = None) -> None:
        """Re-register the restored pools without rebinding the worker's endpoints."""
        with self._tx._get_shutdown_lock():
            if self._transport_state != "parked":
                raise RuntimeError("KV registration requires released pools")
            self._tx._transfer_worker.restore_kv_registrations(deadline=deadline)
            self._registration_epoch += 1
            self._transport_state = "registering"

    def wake_endpoints(self) -> tuple[int, str, int]:
        """Prove rank readiness without exchanging new listener addresses."""
        if self._transport_state != "registering":
            raise RuntimeError("KV transport has no pending registration")
        return self._tx._mapping.rank, self._tx._instance_name, self._registration_epoch

    def publish_wake_endpoints(self, records: list[tuple[int, str, int]]) -> None:
        with self._tx._get_shutdown_lock():
            if (
                self._transport_state != "registering"
                or len(records) != self._tx._mapping.world_size
                or any(
                    record != (rank, self._tx._instance_name, self._registration_epoch)
                    for rank, record in enumerate(sorted(records))
                )
            ):
                raise RuntimeError("Incomplete or mismatched KV registration across ranks")
            self._tx._transfer_worker.resume_transfers()
            self._transport_state = "ready"


@dataclass
class _UnprovenWriter:
    receiver_identity: tuple[str, int]
    tokens: set[tuple[WriteMetaType, bytes]] = field(default_factory=set)
    endpoints: set[str] = field(default_factory=set)
    sender: tuple[str, str] | None = None  # Instance and endpoint at publication.


class SleepWriterTracker:
    """Keep failed publications alive until a writer supplies physical retirement proof."""

    _MAX_WRITERS = 4096
    _WAIT_SECONDS = 0.25

    def __init__(self) -> None:
        self.pending: dict[tuple[int, int], _UnprovenWriter] = {}
        self._overflowed = False
        self._unsent: OrderedDict[tuple[int, int], set[str]] = OrderedDict()
        self._live_cancels: OrderedDict[int, set[str]] = OrderedDict()
        self._next_service_retry = 0.0
        self._changed = threading.Condition()
        self._next_retry = 0.0
        self._probe: threading.Thread | None = None
        self._probe_offset = 0
        self._reap_at: float | None = None

    def __bool__(self) -> bool:
        with self._changed:
            return self._overflowed or bool(self.pending)

    def check_overflow(self) -> None:
        with self._changed:
            if self._overflowed:
                raise RuntimeError(
                    f"KV writer tracking exceeded {self._MAX_WRITERS} unresolved writers. "
                    "Stop outstanding writers and restart decode before releasing KV memory."
                )

    def track_closed_session(self, session: RxSession) -> tuple[tuple[int, int], ...]:
        """Keep unproven publications after logical failure, under the session lock."""
        from .transfer import SessionStatus, WriteMetaType

        if session.status == SessionStatus.TRANSFERRED or session._uses_legacy_bounce:
            return ()
        pending: dict[tuple[int, int], set[tuple[WriteMetaType, bytes]]] = {}
        for task in session._kv_tasks:
            if not task._legacy_published:
                continue
            ranks = session._legacy_outstanding_writers(task, require_physical_proof=True)
            for rank in ranks:
                pending.setdefault((session.disagg_request_id, rank), set()).add(
                    (WriteMetaType.KV, task._kv_result_report_tokens[rank])
                )
            if task.slice_id == 0 and session._aux_slot_quarantined:
                for rank in (
                    task._kv_result_report_tokens.keys()
                    - session._aux_writer_reports
                    - task._unsubmitted_writers
                    - session._legacy_quiesced_writers
                ):
                    pending.setdefault((session.disagg_request_id, rank), set()).add(
                        (WriteMetaType.AUX, task._kv_result_report_tokens[rank])
                    )
        if not pending:
            return ()
        rank = session._receiver._registrar.self_rank_info
        self.track(
            pending,
            (rank.instance_name, rank.instance_rank),
            session._sender_endpoints,
            session._sleep_sender_info,
        )
        return tuple(pending)

    def track(
        self,
        writers: dict[tuple[int, int], set[tuple[WriteMetaType, bytes]]],
        identity: tuple[str, int],
        endpoints: set[str],
        sender: tuple[str, tuple[str, ...]] | None = None,
    ) -> None:
        with self._changed:
            for key, tokens in writers.items():
                if key not in self.pending and len(self.pending) >= self._MAX_WRITERS:
                    # Lost proof permanently prevents unmapping, even if all tracked writers retire.
                    self._overflowed = True
                    self._changed.notify_all()
                    return
                record = self.pending.setdefault(key, _UnprovenWriter(identity))
                record.tokens.update(tokens)
                if sender is None:
                    record.endpoints.update(endpoints)
                else:
                    endpoint = sender[1][key[1]]
                    record.endpoints.add(endpoint)
                    record.sender = (sender[0], endpoint)

    def quiesced(self, rid: int, rank: int) -> None:
        with self._changed:
            self.pending.pop((rid, rank), None)
            self._unsent.pop((rid, rank), None)
            if not self.pending:
                self._changed.notify_all()

    def retire(
        self,
        unique_rid: int,
        peer_rank: int,
        kind: WriteMetaType,
        token: bytes,
        *,
        unsubmitted: bool = False,
    ) -> bool:
        from .transfer import WriteMetaType

        key = (unique_rid, peer_rank)
        with self._changed:
            record = self.pending.get(key)
            if record is None or (kind, token) not in record.tokens:
                return False
            record.tokens.remove((kind, token))
            if unsubmitted:
                record.tokens.discard((WriteMetaType.AUX, token))
            if not record.tokens:
                self.quiesced(unique_rid, peer_rank)
            return True

    def defer_unsent(self, keys: tuple[tuple[int, int], ...], endpoints: set[str]) -> None:
        if not endpoints:
            return
        with self._changed:
            for key in keys:
                record = self.pending.get(key)
                if record is not None and (missing := record.endpoints & endpoints):
                    self._unsent[key] = missing

    def routes_changed(self) -> None:
        """Schedule cleanup on the executor after a mapping is removed or replaced."""
        self._reap_at = 0.0

    def reap_dealers(self, receiver: Receiver, *, force: bool = False) -> None:
        """Close superseded request sockets on the executor thread after their last user."""
        due = self._reap_at
        if due is None or (not force and time.monotonic() < due):
            return
        # The probe thread can invalidate a mapping, but only the executor closes sockets.
        with receiver._sessions_lock, self._changed:
            unused = set(receiver._dealers)
            for peer in receiver._sender_ep_instance_map.values():
                unused.difference_update(peer.sender_endpoints)
            unmapped = len(unused)
            if unused:
                for rid, entry in receiver._sessions.items():
                    session = receiver._resolve_session_entry(rid, entry)
                    if session is not None:
                        unused.difference_update(session._sender_endpoints)
                for record in self.pending.values():
                    unused.difference_update(record.endpoints)
            self._reap_at = (
                time.monotonic() + self._WAIT_SECONDS if len(unused) < unmapped else None
            )
            retired = [receiver._dealers.pop(endpoint) for endpoint in unused]
        for dealer in retired:
            try:
                dealer.stop()
            except zmq.ZMQError as error:
                logger.warning(f"Failed to close retired KV dealer at {dealer.endpoint}: {error}")

    def forget_live_cancels(self, rid: int) -> None:
        """Drop serving retries when the receiver unregisters a session."""
        with self._changed:
            self._live_cancels.pop(rid, None)

    def notify_live_locked(self, session: RxSession, targets: set[str]) -> None:
        """Queue each live cancel once under the session lock, independently of drain proof."""
        if session._closed:
            return
        targets = targets - session._cancelled_sender_endpoints
        if not targets:
            return
        rid = session.disagg_request_id
        receiver = session._receiver
        rank = receiver._registrar.self_rank_info
        # Pass the identity directly so the nonblocking send needs no session lookup.
        sent = receiver.send_cancel_to_senders(
            rid,
            targets,
            nonblocking=True,
            receiver_identity=(rank.instance_name, rank.instance_rank),
        )
        session._cancelled_sender_endpoints.update(sent)
        with self._changed:
            remaining = (self._live_cancels.get(rid, set()) | targets) - sent
            if remaining:
                self._live_cancels[rid] = remaining
            else:
                self._live_cancels.pop(rid, None)

    def retry_unsent(self, receiver: Receiver) -> None:
        """Retry only backpressured cancels during serving, without filling a dead peer's queue."""
        if not self._unsent and not self._live_cancels:
            return
        if time.monotonic() < self._next_service_retry:
            return
        with self._changed:
            self._next_service_retry = time.monotonic() + self._WAIT_SECONDS
            live = [
                self._live_cancels.popitem(last=False)
                for _ in range(min(16, len(self._live_cancels)))
            ]
            batch = []
            for _ in range(min(16, len(self._unsent))):
                key, endpoints = self._unsent.popitem(last=False)
                batch.append((key, endpoints, self.pending[key].receiver_identity))
        for rid, endpoints in live:
            session = receiver._get_session(rid)
            if session is not None:
                with session.lock:
                    self.notify_live_locked(session, endpoints)
        for key, endpoints, identity in batch:
            sent = receiver.send_cancel_to_senders(
                key[0], endpoints, nonblocking=True, receiver_identity=identity
            )
            self.defer_unsent((key,), endpoints - sent)

    def retry(self, receiver: Receiver, *, force: bool = False) -> None:
        targets: dict[tuple[int, tuple[str, int]], set[str]] = {}
        with self._changed:
            now = time.monotonic()
            if not force and now < self._next_retry:
                return
            self._next_retry = now + self._WAIT_SECONDS
            for (rid, _), record in self.pending.items():
                targets.setdefault((rid, record.receiver_identity), set()).update(record.endpoints)
        for (rid, identity), endpoints in targets.items():
            receiver.send_cancel_to_senders(
                rid, endpoints, nonblocking=True, receiver_identity=identity
            )

    def progress_drain(self, receiver: Receiver) -> None:
        """Do not block the executor's drain vote on a remote socket."""
        self.retry(receiver)
        with self._changed:
            if self._probe is not None and self._probe.is_alive():
                return
            if not any(record.sender for record in self.pending.values()):
                return
            self._probe = threading.Thread(
                target=self._check_replacements,
                args=(receiver, time.monotonic() + self._WAIT_SECONDS),
                name="kv-writer-retirement",
                daemon=True,
            )
            self._probe.start()

    def _check_replacements(self, receiver: Receiver, deadline: float) -> None:
        """Only the exact publishing rank at its original endpoint can prove replacement."""
        from .messenger import ZMQMessenger, receive_ready_replies
        from .transfer import MessageType

        with self._changed:
            targets = {}
            for key, record in self.pending.items():
                if record.sender:
                    targets.setdefault(record.sender[1], []).append((key, record))
            if not targets:
                return
            # Rotate a bounded batch of fresh sockets even if earlier peers stay silent.
            peers = list(targets)
            start = self._probe_offset % len(peers)
            capacity = kv_probe_capacity(min(16, len(peers)))
            if not capacity:
                return
            peers = (peers[start:] + peers[:start])[:capacity]
            self._probe_offset = start + len(peers)
        nonce = secrets.token_bytes(32)
        dealers = []
        try:
            for endpoint in peers:
                if time.monotonic() >= deadline:
                    return
                dealer = ZMQMessenger(mode="DEALER", endpoint=endpoint)
                dealers.append(dealer)
                challenge = writer_proof(receiver._rank_info_auth_key, nonce, endpoint, b"", b"")
                dealer.try_send([MessageType.KV_WRITER_IDENTITY, nonce, challenge])
            for response in receive_ready_replies(dealers, deadline=deadline):
                if response is None:
                    continue
                endpoint, frames = response
                if len(frames) != 3:
                    continue
                name, rank, proof = frames
                expected = writer_proof(receiver._rank_info_auth_key, nonce, endpoint, name, rank)
                if not name or not hmac.compare_digest(proof, expected):
                    continue
                # Publication and retirement take these locks in the same order.
                with receiver._sessions_lock, self._changed:
                    for key, record in targets[endpoint]:
                        if (
                            self.pending.get(key) is not record
                            or not record.sender
                            or str(key[1]).encode() != rank
                            or record.sender[0].encode() == name
                        ):
                            continue
                        for bootstrap, peer in list(receiver._sender_ep_instance_map.items()):
                            if (
                                peer.instance_name == record.sender[0]
                                and endpoint in peer.sender_endpoints
                            ):
                                del receiver._sender_ep_instance_map[bootstrap]
                                self.routes_changed()
                        self.quiesced(*key)
        except (TimeoutError, zmq.ZMQError):
            # Silence is not proof of retirement.
            pass
        finally:
            for dealer in dealers:
                dealer.stop()

    def wait_for_retirement(self, receiver: Receiver, deadline: float) -> None:
        while True:
            with self._changed:
                self.check_overflow()
                if not self.pending:
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    peers = sorted({ep for rec in self.pending.values() for ep in rec.endpoints})
                    raise RuntimeError(
                        f"KV writer retirement unconfirmed for {len(self.pending)} writers, peers={peers[:8]}"
                    )
                if self._changed.wait_for(
                    lambda: self._overflowed or not self.pending, min(remaining, self._WAIT_SECONDS)
                ):
                    continue
            if time.monotonic() < deadline:
                self.retry(receiver, force=True)
                self._check_replacements(
                    receiver, min(deadline, time.monotonic() + self._WAIT_SECONDS)
                )


def writer_proof(key: bytes | None, nonce: bytes, endpoint: str, name: bytes, rank: bytes) -> bytes:
    """Bind a fresh challenge to the contacted writer, its rank and its instance."""
    payload = b"kv-writer-v1" + nonce + b"\0".join((endpoint.encode(), name, rank))
    return hmac.digest(key, payload, "sha256") if key else hashlib.sha256(payload).digest()


def writer_registration_ack(
    key: bytes | None, challenge: bytes, ack: bytes, endpoint: str, instance: str, rank: int
) -> bytes:
    """Bind the registration result to the responding writer and this attempt."""
    return ack + writer_proof(
        key, b"register" + challenge + ack, endpoint, instance.encode(), str(rank).encode()
    )

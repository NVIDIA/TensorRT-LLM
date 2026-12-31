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

from .registration import kv_probe_capacity

if TYPE_CHECKING:
    from ..transceiver import KvCacheTransceiverV2
    from .transfer import Receiver, WriteMetaType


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
        self._tx.validate_sleep_ownership()

    def has_pending_sleep_work(self) -> bool:
        """Progress cancellation fences and writers that outlive their receive sessions."""
        return (
            self._tx.has_pending_sleep_sessions()
            or self._tx._transfer_worker.has_pending_sleep_work()
        )

    def check_sleep_peers(self) -> None:
        self._tx._transfer_worker.check_sleep_peers()

    def prepare_sleep(self) -> None:
        """Run with the executor parked, before any irreversible resource release."""
        self.validate_sleep_ownership()
        with self._tx._get_shutdown_lock():
            if self._transport_state != "ready":
                raise RuntimeError(
                    f"KV transport cannot prepare sleep from {self._transport_state}"
                )
            if self._tx.has_pending_sleep_sessions():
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

    def cancel_proof(self) -> tuple[str, bytes] | None:
        if self.sender is None:
            return None
        return self.sender[0], next(iter(self.tokens))[1]


@dataclass
class _ClosedCancel:
    endpoints: set[str]
    receiver_identity: tuple[str, int]
    writer: tuple[str, bytes] | None


class _CancelRetries:
    """Bound serving retries to unsent notifications, independent of retirement proof."""

    _BATCH_SIZE = 16
    _RETRY_INTERVAL_S = 0.25

    def __init__(self, lock: threading.Condition) -> None:
        self._lock = lock
        self.live: OrderedDict[int, set[str]] = OrderedDict()
        self.closed: OrderedDict[tuple[int, int], _ClosedCancel] = OrderedDict()
        self._next_retry = 0.0

    def update_live(self, rid: int, targets: set[str], sent: set[str]) -> None:
        with self._lock:
            remaining = (self.live.get(rid, set()) | targets) - sent
            if remaining:
                self.live[rid] = remaining
            else:
                self.live.pop(rid, None)

    def forget_live(self, rid: int) -> None:
        with self._lock:
            self.live.pop(rid, None)

    def take_due(
        self,
    ) -> tuple[list[tuple[int, set[str]]], list[tuple[tuple[int, int], _ClosedCancel]]] | None:
        """Detach a bounded batch before taking session locks or sending messages."""
        if not self.live and not self.closed:
            return None
        with self._lock:
            now = time.monotonic()
            if now < self._next_retry:
                return None
            self._next_retry = now + self._RETRY_INTERVAL_S
            live = [
                self.live.popitem(last=False) for _ in range(min(self._BATCH_SIZE, len(self.live)))
            ]
            closed = [
                self.closed.popitem(last=False)
                for _ in range(min(self._BATCH_SIZE, len(self.closed)))
            ]
            return live, closed


class SleepWriterTracker:
    """Keep failed publications alive until a writer supplies physical retirement proof."""

    _MAX_WRITERS = 4096
    _WAIT_SECONDS = 0.25

    def __init__(self) -> None:
        self.pending: dict[tuple[int, int], _UnprovenWriter] = {}
        self._overflowed = False
        self._changed = threading.Condition()
        self.cancels = _CancelRetries(self._changed)
        self._next_retry = 0.0
        self._probe: threading.Thread | None = None
        self._probe_offset = 0

    def __bool__(self) -> bool:
        with self._changed:
            return self._overflowed or bool(self.pending)

    def check_overflow(self) -> None:
        """Raise if tracking overflow lost evidence needed to release registered memory."""
        with self._changed:
            if self._overflowed:
                raise RuntimeError(
                    f"KV writer tracking exceeded {self._MAX_WRITERS} unresolved writers. "
                    "Stop outstanding writers. Restart the generation workers "
                    "before releasing KV memory."
                )

    def track(
        self,
        writers: dict[tuple[int, int], set[tuple[WriteMetaType, bytes]]],
        identity: tuple[str, int],
        endpoints: set[str],
        sender: tuple[str, tuple[str, ...]] | None = None,
    ) -> None:
        """Track published KV and AUX tokens until all writers retire.

        Args:
            writers: Outstanding tokens by request ID and context rank.
            identity: Generation instance and rank for cancellation.
            endpoints: Fallback routes used only when sender is absent.
            sender: Context instance and endpoints indexed by writer rank.
        """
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
        """Release the writer and its queued cancellation after confirmed retirement."""
        with self._changed:
            self.pending.pop((rid, rank), None)
            self.cancels.closed.pop((rid, rank), None)
            if not self.pending:
                self._changed.notify_all()

    def acknowledge(self, rid: int, rank: int, token: bytes | None) -> None:
        """Accept the session ACK for request ``rid`` from context ``rank``.

        For a tagged sender, ``token`` must match an outstanding publication.
        """
        with self._changed:
            record = self.pending.get((rid, rank))
            if record is None:
                return
            if record.sender is not None and not any(t == token for _, t in record.tokens):
                return
            self.quiesced(rid, rank)

    def rejected_writer(self, rid: int, rank: int, token: bytes, endpoint: str) -> str | None:
        """Return the stale sender for request ``rid`` and context ``rank``.

        Both the writer ``endpoint`` and KV ``token`` must match the publication.
        """
        from .transfer import WriteMetaType

        with self._changed:
            record = self.pending.get((rid, rank))
            if (
                record is not None
                and record.sender is not None
                and record.sender[1] == endpoint
                and (WriteMetaType.KV, token) in record.tokens
            ):
                return record.sender[0]
        return None

    def retire(
        self,
        unique_rid: int,
        peer_rank: int,
        kind: WriteMetaType,
        token: bytes,
        *,
        unsubmitted: bool = False,
    ) -> bool:
        """Consume a matching result for request ``unique_rid`` and writer ``peer_rank``.

        Match both the write ``kind`` and publication ``token``. If ``unsubmitted``
        is true, also retire the paired AUX write.
        """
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
        """Keep backpressured ``endpoints`` for the closed session's request and rank ``keys``."""
        if not endpoints:
            return
        with self._changed:
            for key in keys:
                record = self.pending.get(key)
                if record is not None and (missing := record.endpoints & endpoints):
                    self.cancels.closed[key] = _ClosedCancel(
                        missing, record.receiver_identity, record.cancel_proof()
                    )

    def exclude_writer_endpoints(self, unused: set[str]) -> None:
        """Keep routes to writers whose physical retirement is still unconfirmed."""
        with self._changed:
            for record in self.pending.values():
                unused.difference_update(record.endpoints)

    def retry(self, receiver: Receiver, *, force: bool = False) -> bool:
        """Send pending cancels through ``receiver``. Return whether a round ran.

        Set ``force`` to bypass the retry interval.
        """
        targets: dict[tuple[int, tuple[str, int], tuple[str, bytes] | None], set[str]] = {}
        with self._changed:
            now = time.monotonic()
            if not force and now < self._next_retry:
                return False
            self._next_retry = now + self._WAIT_SECONDS
            for (rid, _), record in self.pending.items():
                writer = record.cancel_proof()
                targets.setdefault((rid, record.receiver_identity, writer), set()).update(
                    record.endpoints
                )
        for (rid, identity, writer), endpoints in targets.items():
            receiver.send_cancel_to_senders(
                rid, endpoints, nonblocking=True, receiver_identity=identity, writer=writer
            )

        return True

    def progress_drain(self, receiver: Receiver, *, deadline: float | None = None) -> None:
        """Share one retry and probe round between nonblocking votes and parked preparation."""
        if not self.retry(receiver, force=deadline is not None):
            return
        with self._changed:
            if self._probe is not None and self._probe.is_alive():
                return
            if not any(record.sender for record in self.pending.values()):
                return
            probe_deadline = time.monotonic() + self._WAIT_SECONDS
            if deadline is None:
                self._probe = threading.Thread(
                    target=self._check_replacements,
                    args=(receiver, probe_deadline),
                    name="kv-writer-retirement",
                    daemon=True,
                )
                self._probe.start()
                return
        self._check_replacements(receiver, min(deadline, probe_deadline))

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
                        # The old worker may still have native writes in flight after
                        # releasing its listener. Rediscover it only for future work.
                        receiver.invalidate_sender_locked(record.sender[0], endpoint)
        except (TimeoutError, zmq.ZMQError):
            # Silence is not proof of retirement.
            pass
        finally:
            for dealer in dealers:
                dealer.stop()

    def wait_for_retirement(self, receiver: Receiver, deadline: float) -> None:
        """Use ``receiver`` to drain all writers or raise at the monotonic ``deadline``."""
        while True:
            if self.pending:
                receiver._drain_writer_rejections(drain_all=True)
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
                self.progress_drain(receiver, deadline=deadline)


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

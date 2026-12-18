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

import threading
import time
import weakref
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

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
            if self._transport_state == "prepared":
                self._tx._transfer_worker.resume_transfers()
                self._transport_state = "ready"

    def stop_before_kv_unmap(self) -> None:
        with self._tx._get_shutdown_lock():
            if self._transport_state != "prepared":
                raise RuntimeError("KV transport missing PREPARE before unmap")
            self._transport_state = "stopped"
            self._tx._transfer_worker.stop_for_sleep()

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


class SleepWriterTracker:
    """Keep failed publications alive until a writer supplies physical retirement proof."""

    _MAX_WRITERS = 4096
    _WAIT_SECONDS = 0.25

    def __init__(self) -> None:
        self.pending: dict[tuple[int, int], _UnprovenWriter] = {}
        self._changed = threading.Condition()
        self._overflow = False
        self._next_retry = 0.0

    def __bool__(self) -> bool:
        return bool(self.pending) or self._overflow

    def track_closed_session(self, session: RxSession) -> bool:
        """Keep unproven publications after logical failure, under the session lock."""
        from .transfer import SessionStatus, WriteMetaType

        if session.status == SessionStatus.TRANSFERRED or session._uses_legacy_bounce:
            return False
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
            return False
        rank = session._receiver._registrar.self_rank_info
        self.track(pending, (rank.instance_name, rank.instance_rank), session._sender_endpoints)
        return True

    def track(
        self,
        writers: dict[tuple[int, int], set[tuple[WriteMetaType, bytes]]],
        identity: tuple[str, int],
        endpoints: set[str],
    ) -> None:
        with self._changed:
            for key, tokens in writers.items():
                if key not in self.pending and len(self.pending) >= self._MAX_WRITERS:
                    # Losing even one token makes a future unmap unsafe, including
                    # after all retained records have settled.
                    if not self._overflow:
                        from tensorrt_llm import logger

                        logger.error(
                            "KV writer tracking capacity exceeded. Restart before KV sleep."
                        )
                    self._overflow = True
                    return
                record = self.pending.setdefault(key, _UnprovenWriter(identity))
                record.tokens.update(tokens)
                record.endpoints.update(endpoints)

    def quiesced(self, rid: int, rank: int) -> None:
        with self._changed:
            self.pending.pop((rid, rank), None)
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

    def wait_for_retirement(self, deadline: float) -> None:
        with self._changed:
            if self._overflow:
                raise RuntimeError("KV writer tracking capacity exceeded. Restart before KV sleep.")
            timeout = min(self._WAIT_SECONDS, max(0.0, deadline - time.monotonic()))
            if not self._changed.wait_for(lambda: not self.pending, timeout):
                peers = sorted(
                    {endpoint for record in self.pending.values() for endpoint in record.endpoints}
                )
                raise RuntimeError(
                    f"KV writer retirement unconfirmed for {len(self.pending)} writers, peers={peers[:8]}"
                )

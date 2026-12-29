# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
"""Request-scoped, observational KV transfer correlation, independent of transport."""

import threading
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from tensorrt_llm import _profiler
from tensorrt_llm._torch.disaggregation.diagnostics import get_request_id, get_request_id_scope
from tensorrt_llm._torch.disaggregation.kv_cache_transceiver import (
    BindKvCacheTransceiver,
    CtxTransferStatus,
    GenTransferStatus,
    KvCacheTransceiver,
    TransferTerminalOutcome,
    is_disagg_inflight_cancel_enabled,
)
from tensorrt_llm._torch.disaggregation.orchestration.cancellation import (
    cancelled_receive_failed,
    transfer_failure_cause,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm.bindings import LlmRequestState

_Direction = Literal["send", "recv"]


@dataclass
class _KvTransferRecord:
    request: LlmRequest | weakref.ReferenceType[LlmRequest]
    key: tuple[int, _Direction]
    request_id: int
    transfer_id: int
    request_id_scope: str
    status_id: int
    direction: _Direction
    state_at_submission: LlmRequestState
    metadata: dict[str, _profiler.MetadataValue] | None = None
    cancel_requested: bool = False
    send_failed: bool = False

    @property
    def admission_uncertain(self) -> bool:
        """Only requests with unknown admission use weak references."""
        return isinstance(self.request, weakref.ReferenceType)

    def native_outcome(self, outcome: TransferTerminalOutcome) -> TransferTerminalOutcome:
        """Separate cancellation from errors that share the native error status."""
        req = self.get_request()
        if req is None or outcome == "complete":
            return outcome
        if transfer_failure_cause(req) is not None:
            return "failed"
        if self.cancel_requested or getattr(req, "kv_cache_transfer_cancelled", False) is True:
            return "cancelled"
        return outcome

    def receive_failed(self, retiring: LlmRequest) -> bool:
        """V2 can stamp the failure on the sibling that retires a shared receive."""
        first = self.get_request()
        return cancelled_receive_failed(retiring) or (
            first is not None and first is not retiring and cancelled_receive_failed(first)
        )

    def get_request(self) -> LlmRequest | None:
        """Resolve the retained request, returning None after a weak
        reference expires.
        """
        return self.request() if isinstance(self.request, weakref.ReferenceType) else self.request


_TransferIndex = dict[tuple[_Direction, int], dict[tuple[int, _Direction], _KvTransferRecord]]


class _SendObserver:
    """Preserve retired sends across partial polls without owning transport state."""

    def __init__(self, index: _TransferIndex) -> None:
        self._index = index
        self.ready: dict[int, TransferTerminalOutcome] = {}

    def __contains__(self, rid: int) -> bool:
        return ("send", rid) in self._index

    def mark_failed(self, rid: int) -> None:
        """Remember a failure while the session may still own pages."""
        for record in self._index.get(("send", rid), {}).values():
            record.send_failed = True

    def has_failed(self, rid: int) -> bool:
        return any(record.send_failed for record in self._index.get(("send", rid), {}).values())

    def settled(self, rid: int, outcome: TransferTerminalOutcome) -> None:
        if rid in self:
            self.ready[rid] = outcome


class KvTransferProfiler:
    """Correlate admissions with owner-reported retirements on one transceiver.

    The owner drives every operation. The profiler holds a weak reference to it
    and never polls the transport or decides when to release its resources.
    """

    def __init__(self, transceiver: KvCacheTransceiver, backend: str, rank: int) -> None:
        self._owner = weakref.ref(transceiver)
        self._backend = backend
        self._rank = rank
        self._records_lock = threading.RLock()
        self._records: dict[tuple[int, _Direction], _KvTransferRecord] = {}
        self._records_by_status: _TransferIndex = {}
        self._sends = _SendObserver(self._records_by_status)
        self._receive_state_records: dict[tuple[int, _Direction], _KvTransferRecord] = {}

    @property
    def _transceiver(self) -> KvCacheTransceiver:
        """Callbacks from live operations always have a transceiver."""
        owner = self._owner()
        assert owner is not None
        return owner

    def _register(self, req: LlmRequest, direction: _Direction) -> _KvTransferRecord:
        """Index one observation by request identity, direction, and native
        status ID.
        """
        with self._records_lock:
            request_id = req.request_id
            params = req.py_disaggregated_params
            status_id = self._transceiver.status_request_id(req)
            record = _KvTransferRecord(
                req,
                (id(req), direction),
                request_id,
                get_request_id(req),
                get_request_id_scope(
                    params,
                    id_allocated_locally=getattr(req, "py_disagg_id_allocated_locally", False),
                ),
                status_id,
                direction,
                req.state,
            )
            status_key = (direction, status_id)
            indexed = self._records_by_status.get(status_key, {})
            for old in list(indexed.values()):
                if old.admission_uncertain:
                    # Numeric status cannot distinguish the uncertain older generation.
                    # Discard only its observation, without terminal or release claims.
                    self._discard(old)
            if direction == "send":
                self._transceiver._send_observer = self._sends
            self._records[record.key] = record
            self._records_by_status.setdefault(status_key, {})[record.key] = record
            if direction == "recv" and self._transceiver.receive_completion_uses_request_state:
                self._receive_state_records[record.key] = record
            return record

    def _metadata(self, record: _KvTransferRecord) -> dict[str, _profiler.MetadataValue]:
        """Cache request aliases and transport fields for this observation."""
        if record.metadata is None:
            req = record.get_request()
            if req is None:
                raise RuntimeError("KV observation request expired")
            record.metadata = {
                "kv.request_id": record.request_id,
                "kv.transfer_id": record.transfer_id,
                "kv.request_id_scope": record.request_id_scope,
                "kv.aliases": {
                    "request": record.request_id,
                    "transfer": record.transfer_id,
                    "status": record.status_id,
                },
                "kv.role": "context" if record.direction == "send" else "generation",
                "kv.direction": record.direction,
                "kv.backend": self._backend,
                "kv.rank": self._rank,
                "kv.prompt_tokens": req.prompt_len,
            }
            instance = getattr(self._transceiver, "_instance_name", None)
            if isinstance(instance, str) and instance:
                record.metadata["kv.instance"] = instance
        return record.metadata

    def _terminal_metadata(
        self, record: _KvTransferRecord, outcome: TransferTerminalOutcome
    ) -> dict[str, _profiler.MetadataValue]:
        """Count rank-local bytes once, after the receiver publishes its final size."""
        fields = self._metadata(record)
        if record.direction == "recv" and outcome == "complete":
            size = getattr(record.get_request(), "kv_cache_transfer_local_size", None)
            if type(size) is int and size >= 0:
                return {**fields, "kv.transfer_bytes": size}
        return fields

    def _discard(self, record: _KvTransferRecord) -> None:
        """Remove observation indexes without changing transfer resource
        ownership.
        """
        with self._records_lock:
            if self._records.get(record.key) is not record:
                return
            self._records.pop(record.key, None)
            status_key = (record.direction, record.status_id)
            indexed = self._records_by_status.get(status_key)
            if indexed is not None:
                indexed.pop(record.key, None)
                if not indexed:
                    self._records_by_status.pop(status_key, None)
            self._receive_state_records.pop(record.key, None)
            if record.direction == "send" and not indexed:
                self._sends.ready.pop(record.status_id, None)
            if not self._records:
                # A weak request callback can outlive the transceiver.
                owner = self._owner()
                if owner is not None and owner._send_observer is self._sends:
                    owner._send_observer = None

    def observation_active(self) -> bool:
        """Drop stale observations when the selected profiling window is
        inactive.
        """
        if _profiler.custom_region_active("kv"):
            return True
        # An emptied dict can retain deleted entries; avoid traversing that
        # historical table after capture-window observations have been dropped.
        if self._records:
            for record in list(self._records.values()):
                self._discard(record)
        return False

    def _finish(self, record: _KvTransferRecord, outcome: TransferTerminalOutcome) -> None:
        """Emit one terminal observation and remove its indexes even if
        recording fails.
        """
        with self._records_lock:
            if self._records.get(record.key) is not record:
                return
            try:
                if isinstance(self._transceiver, BindKvCacheTransceiver):
                    try:
                        outcome = record.native_outcome(outcome)
                    except _profiler.OBSERVATION_ERRORS as error:
                        _profiler.warn_profiler_failure(
                            "trtllm::kv_transfer", "kv", "native outcome", error
                        )
                with _profiler.record_function_metadata_scope(
                    f"trtllm::kv_transfer_{outcome}",
                    "kv",
                    lambda: self._terminal_metadata(record, outcome),
                ):
                    pass
            finally:
                self._discard(record)

    def _submission_failed(self, record: _KvTransferRecord) -> None:
        """Retain observations according to resource ownership after
        admission errors.
        """
        req = record.get_request()
        if req is None:
            self._discard(record)
            return
        try:
            ownership = self._transceiver.transfer_resource_ownership(req)
        except _profiler.OBSERVATION_ERRORS as error:
            # Failed observation cannot turn unknown admission into safe rejection.
            _profiler.warn_profiler_failure(
                "trtllm::kv_transfer", "kv", "admission ownership", error
            )
            ownership = None
        if ownership is False:
            self._finish(record, "failed")
        elif ownership is None:
            with self._records_lock:
                indexed = self._records_by_status.get((record.direction, record.status_id), {})
                if any(other is not record for other in indexed.values()):
                    # A numeric terminal ID cannot distinguish this failed admission.
                    self._discard(record)
                    return
            # Keep no strong failed-request owner when native admission is unknown.
            # Native owners/callers still determine release and request lifetime.
            try:
                record.request = weakref.ref(req, lambda reference: self._discard(record))
            except TypeError as error:
                # A non-weak-referenceable request cannot support bounded observation.
                _profiler.warn_profiler_failure(
                    "trtllm::kv_transfer", "kv", "weak observation", error
                )
                self._discard(record)

    def submit(
        self,
        req: LlmRequest,
        direction: _Direction,
        submit: Callable[[LlmRequest], None],
        *,
        synchronous: bool = False,
    ) -> None:
        """Observe an active admission, preserving transport results and exceptions."""
        existing = self._records.get((id(req), direction))
        if existing is not None:
            result = submit(req)
            # Successful retry restores the ordinary admitted-request lifetime.
            if existing.admission_uncertain:
                existing.cancel_requested = False
                existing.request = req
            if synchronous or req.state == LlmRequestState.DISAGG_TRANS_ERROR:
                self._observe_request_terminal(existing)
            return result
        try:
            continuation = self._transceiver.is_transfer_continuation(
                req, send=direction == "send", synchronous=synchronous
            )
        except _profiler.OBSERVATION_ERRORS as error:
            _profiler.warn_profiler_failure("trtllm::kv_transfer", "kv", "admission", error)
            continuation = False
        if continuation:
            return submit(req)
        try:
            record = self._register(req, direction)
        except _profiler.OBSERVATION_ERRORS as error:
            # Identity/accessor setup is observational; always perform admission.
            _profiler.warn_profiler_failure("trtllm::kv_transfer", "kv", "registration", error)
            record = None
        if record is None:
            return submit(req)
        name = "trtllm::kv_transfer_sync" if synchronous else "trtllm::kv_transfer_submit"
        try:
            with _profiler.record_function_metadata_scope(
                name, "kv", lambda: self._metadata(record)
            ):
                result = submit(req)
        except BaseException:
            # Preserve the admission exception, even after partial resource admission.
            self._submission_failed(record)
            raise
        if synchronous or req.state == LlmRequestState.DISAGG_TRANS_ERROR:
            self._observe_request_terminal(record)
        return result

    def _observe_request_terminal(
        self, record: _KvTransferRecord, *, require_unowned: bool = False
    ) -> None:
        """Settle terminal request states unless the resource owner still
        reports ownership.
        """
        req = record.get_request()
        if req is None:
            self._discard(record)
        elif req.state in (
            LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE,
            LlmRequestState.DISAGG_TRANS_ERROR,
        ):
            if record.admission_uncertain and req.state == record.state_at_submission:
                return
            # V2 terminal state can precede a refused close; its owner decides release.
            try:
                owned = self._transceiver.transfer_resource_ownership(req)
            except _profiler.OBSERVATION_ERRORS as error:
                _profiler.warn_profiler_failure(
                    "trtllm::kv_transfer", "kv", "terminal ownership", error
                )
                return
            if owned is False or (not require_unowned and owned is not True):
                outcome: TransferTerminalOutcome = (
                    "complete"
                    if req.state == LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
                    else "failed"
                )
                self._finish(record, outcome)

    def context_polled(self, result: CtxTransferStatus) -> None:
        """Consume safely retired sends after a successful status poll."""
        if not self._records or not self.observation_active():
            return
        try:
            outcomes = self._sends.ready.copy()
        except _profiler.OBSERVATION_ERRORS as error:
            # Status/result preservation takes priority over observational extraction.
            _profiler.warn_profiler_failure("trtllm::kv_transfer", "kv", "send outcomes", error)
            outcomes = {}
        for status_id in result.completed_request_ids:
            outcomes.setdefault(status_id, "complete")
        for status_id in result.error_request_ids:
            outcomes.setdefault(status_id, "failed")
        for status_id, outcome in outcomes.items():
            for record in list(self._records_by_status.get(("send", status_id), {}).values()):
                self._finish(record, outcome)

    def _cancellation_record(
        self, req: LlmRequest, direction: _Direction
    ) -> _KvTransferRecord | None:
        """A sibling can retire the shared receive, but a reused numeric ID cannot."""
        record = self._records.get((id(req), direction))
        if record is not None or direction == "send" or not self._records:
            return record
        try:
            group = getattr(req, "py_sequence_group", None)
            if group is not None and not self._transceiver.receive_completion_uses_request_state:
                key = ("recv", self._transceiver.status_request_id(req))
                with self._records_lock:
                    for candidate in self._records_by_status.get(key, {}).values():
                        first = candidate.get_request()
                        if (
                            not candidate.admission_uncertain
                            and getattr(first, "py_sequence_group", None) is group
                        ):
                            return candidate
        except _profiler.OBSERVATION_ERRORS as error:
            _profiler.warn_profiler_failure("trtllm::kv_transfer", "kv", "receive lookup", error)
        return None

    def generation_poll_failed(self) -> None:
        """Recover earlier retirements without replacing the poll exception."""
        # A failed poll can have retired earlier receives without returning their ids.
        try:
            if self.observation_active():
                for record in list(self._records.values()):
                    if record.direction == "recv":
                        try:
                            self._observe_request_terminal(record, require_unowned=True)
                        except Exception as error:
                            # Continue settling later receives after one observation fails.
                            _profiler.warn_profiler_failure(
                                "trtllm::kv_transfer", "kv", "receive settlement", error
                            )
        except Exception as error:
            _profiler.warn_profiler_failure("trtllm::kv_transfer", "kv", "receive recovery", error)

    def generation_polled(self, result: GenTransferStatus) -> None:
        """Settle receive observations from status IDs or C++ request mutations."""
        if not self._records or not self.observation_active():
            return
        for req in result.cancelled_requests:
            record = self._cancellation_record(req, "recv")
            if record is not None:
                failed = record.receive_failed(req) or record.status_id in getattr(
                    result, "backend_failed_request_ids", ()
                )
                self._finish(record, "failed" if failed else "cancelled")
        for status_ids, outcome in (
            (result.completed_request_ids, "complete"),
            (result.error_request_ids, "failed"),
        ):
            for status_id in status_ids:
                for record in list(self._records_by_status.get(("recv", status_id), {}).values()):
                    self._finish(record, outcome)
        # Native receive polling returns no ids; request mutation is its only evidence.
        for record in list(self._receive_state_records.values()):
            self._observe_request_terminal(record)

    def sync_receives_reaped(self, retired: bool) -> None:
        """Clear stale windows even when the reaper made no progress."""
        if self._records and self.observation_active() and retired:
            # The reaper reports progress without IDs. Other receives may still own pages.
            for record in list(self._records.values()):
                if record.direction == "recv":
                    self._observe_request_terminal(record, require_unowned=True)

    def cancellation_result(self, req: LlmRequest, cancelled: bool) -> None:
        """Record an accepted cancellation only when the runtime confirms retirement."""
        if self._receive_state_records:
            # Local refusal can still be followed by a peer's accepted cancellation.
            record = self._receive_state_records.get((id(req), "recv"))
            if record is not None:
                record.cancel_requested = True
        if not cancelled or not self._records or not self.observation_active():
            return
        # In-flight cancellation acknowledges the request. Status still decides the outcome.
        if not (
            is_disagg_inflight_cancel_enabled()
            and self._transceiver.supports_inflight_request_cancellation() is True
        ):
            directions: tuple[_Direction, ...] = ("send", "recv")
            for direction in directions:
                record = self._cancellation_record(req, direction)
                if record is not None:
                    outcome: TransferTerminalOutcome = (
                        "failed" if record.send_failed else "cancelled"
                    )
                    if direction == "send":
                        try:
                            outcome = self._sends.ready.get(record.status_id, outcome)
                        except _profiler.OBSERVATION_ERRORS as error:
                            _profiler.warn_profiler_failure(
                                "trtllm::kv_transfer", "kv", "send cancellation outcome", error
                            )
                    elif record.receive_failed(req):
                        outcome = "failed"
                    self._finish(record, outcome)

    def shutdown_complete(self) -> None:
        """Discard uncertain requests after the owner finishes shutdown."""
        for record in list(self._records.values()):
            outcome = (
                self._sends.ready.get(record.status_id) if record.direction == "send" else None
            )
            if outcome is None:
                req = record.get_request()
                try:
                    owned = (
                        self._transceiver.transfer_resource_ownership(req)
                        if req is not None
                        else None
                    )
                except _profiler.OBSERVATION_ERRORS as error:
                    _profiler.warn_profiler_failure(
                        "trtllm::kv_transfer", "kv", "shutdown ownership", error
                    )
                    owned = None
                if owned is not False:
                    self._discard(record)
                    continue
                outcome = "failed" if record.send_failed else "cancelled"
            self._finish(record, outcome)

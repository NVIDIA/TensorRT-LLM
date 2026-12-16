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
from types import TracebackType
from typing import Any, Literal

import torch

from tensorrt_llm import _profiler
from tensorrt_llm._torch.disaggregation.base.transfer import get_wire_request_id
from tensorrt_llm._torch.disaggregation.kv_cache_transceiver import (
    BindKvCacheTransceiver,
    CtxTransferStatus,
    GenTransferStatus,
    KvCacheTransceiver,
    SendTerminalOutcome,
    is_disagg_inflight_cancel_enabled,
)
from tensorrt_llm._torch.disaggregation.orchestration.cancellation import ReceiveCancellation
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm.bindings import LlmRequestState

_Direction = Literal["send", "recv"]
_OBSERVATION_ERRORS = (AttributeError, LookupError, TypeError, ValueError, RuntimeError, OSError)


def _cancelled_receive_failed(req: LlmRequest) -> bool:
    """A receive can retire before the coordinator updates the request state."""
    return (
        req.state == LlmRequestState.DISAGG_TRANS_ERROR
        or getattr(req, "py_kv_transfer_timed_out", False) is True
        or getattr(req, "py_kv_transfer_committed_cause", None) in ("error", "timeout")
        or getattr(req, "py_kv_receive_cancel_outcome", None) is ReceiveCancellation.FAILED
        or getattr(req, "py_kv_receive_cancel_disposition", None) is ReceiveCancellation.FAILED
    )


@dataclass
class _KvTransferRecord:
    request: LlmRequest | weakref.ReferenceType[LlmRequest]
    key: tuple[int, _Direction]
    request_id: int
    transfer_id: int
    status_id: int
    role: Literal["context", "generation"]
    direction: _Direction
    state_at_submission: LlmRequestState
    metadata: dict[str, _profiler.MetadataValue] | None = None
    admission_uncertain: bool = False
    cancel_requested: bool = False

    def native_outcome(self, outcome: SendTerminalOutcome) -> SendTerminalOutcome:
        """Separate cancellation from errors that share the native error status."""
        req = self.get_request()
        if req is None or outcome == "complete":
            return outcome
        if (
            getattr(req, "py_kv_transfer_timed_out", False) is True
            or getattr(req, "kv_cache_transfer_timed_out", False) is True
            or getattr(req, "kv_cache_transfer_failed", False) is True
        ):
            return "failed"
        if self.cancel_requested or getattr(req, "kv_cache_transfer_cancelled", False) is True:
            return "cancelled"
        return outcome

    def receive_failed(self, retiring: LlmRequest) -> bool:
        """V2 can stamp the failure on the sibling that retires a shared receive."""
        first = self.get_request()
        return _cancelled_receive_failed(retiring) or (
            first is not None and first is not retiring and _cancelled_receive_failed(first)
        )

    def get_request(self) -> LlmRequest | None:
        """Resolve the retained request, returning None after a weak
        reference expires.
        """
        return self.request() if isinstance(self.request, weakref.ReferenceType) else self.request


class _ProfiledKvCacheTransceiver(KvCacheTransceiver):
    """Delegate the current ABC while recording submit and terminal observations.

    Args:
        transceiver: The factory-selected native or Python resource owner.
        backend: Its resolved transport name, used only in metadata.
        rank: Its instance rank, used only in metadata.

    No method adds polling or collectives. Unknown admission exceptions retain
    weak request observations only; request expiry drops observation, not native
    resources, and is not recorded as safe cancellation.
    """

    def __init__(self, transceiver: KvCacheTransceiver, backend: str, rank: int) -> None:
        self._transceiver = transceiver
        self._backend = backend
        self._rank = rank
        self._records_lock = threading.RLock()
        self._records: dict[tuple[int, _Direction], _KvTransferRecord] = {}
        self._records_by_status: dict[
            tuple[_Direction, int], dict[tuple[int, _Direction], _KvTransferRecord]
        ] = {}
        self._receive_state_records: dict[tuple[int, _Direction], _KvTransferRecord] = {}

    def __getattr__(self, name: str) -> object:
        # Backend capabilities read by orchestration belong to the resource owner.
        return getattr(self._transceiver, name)

    def __enter__(self) -> "_ProfiledKvCacheTransceiver":
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_val: BaseException | None,
        _exc_tb: TracebackType | None,
    ) -> None:
        self.shutdown()

    @property
    def kv_transfer_timeout_ms(self) -> int | None:
        return self._transceiver.kv_transfer_timeout_ms

    @property
    def reads_unique_tokens(self) -> bool:
        return self._transceiver.reads_unique_tokens

    @property
    def pipeline_transfer_enabled(self) -> bool:
        return self._transceiver.pipeline_transfer_enabled

    @property
    def consumes_transfer_buffer(self) -> bool:
        return self._transceiver.consumes_transfer_buffer

    def has_inflight_transfer(self, req: LlmRequest) -> bool:
        return self._transceiver.has_inflight_transfer(req)

    def has_retired_send_session(self, req: LlmRequest) -> bool:
        return self._transceiver.has_retired_send_session(req)

    def context_transfer_is_waiting_for_peer(self, req: LlmRequest) -> bool:
        return self._transceiver.context_transfer_is_waiting_for_peer(req)

    def context_transfer_peer_ready_time(self, req: LlmRequest) -> float | None:
        return self._transceiver.context_transfer_peer_ready_time(req)

    def transfer_resource_ownership(self, req: LlmRequest) -> bool | None:
        return self._transceiver.transfer_resource_ownership(req)

    def is_transfer_continuation(self, req: LlmRequest, *, send: bool) -> bool:
        return self._transceiver.is_transfer_continuation(req, send=send)

    def status_request_id(self, req: LlmRequest) -> int:
        return self._transceiver.status_request_id(req)

    def start_send_terminal_outcome_observation(self, req: LlmRequest) -> None:
        self._transceiver.start_send_terminal_outcome_observation(req)

    def stop_send_terminal_outcome_observation(self, req: LlmRequest) -> None:
        self._transceiver.stop_send_terminal_outcome_observation(req)

    def get_send_terminal_outcome(self, req: LlmRequest) -> SendTerminalOutcome | None:
        return self._transceiver.get_send_terminal_outcome(req)

    def get_send_terminal_outcomes(self) -> dict[int, SendTerminalOutcome]:
        return self._transceiver.get_send_terminal_outcomes()

    def get_pending_send_failures(self) -> set[int]:
        return self._transceiver.get_pending_send_failures()

    @property
    def receive_completion_uses_request_state(self) -> bool:
        return self._transceiver.receive_completion_uses_request_state

    def supports_inflight_request_cancellation(self) -> bool:
        return self._transceiver.supports_inflight_request_cancellation()

    def supports_idle_request_cancellation(self, req: LlmRequest | None = None) -> bool:
        return self._transceiver.supports_idle_request_cancellation(req)

    def has_poisoned_transfer_buffer(self) -> bool:
        return self._transceiver.has_poisoned_transfer_buffer()

    def _register(self, req: LlmRequest, direction: _Direction) -> _KvTransferRecord:
        """Index one observation by request identity, direction, and native
        status ID.
        """
        with self._records_lock:
            request_id = req.request_id
            transfer_id = get_wire_request_id(req.py_disaggregated_params, request_id)
            status_id = self.status_request_id(req)
            record = _KvTransferRecord(
                req,
                (id(req), direction),
                request_id,
                transfer_id,
                status_id,
                "context" if direction == "send" else "generation",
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
            if direction == "send" and not indexed:
                self._transceiver.start_send_terminal_outcome_observation(req)
            self._records[record.key] = record
            self._records_by_status.setdefault(status_key, {})[record.key] = record
            if direction == "recv" and self.receive_completion_uses_request_state:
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
                "kv.aliases": {
                    "request": record.request_id,
                    "transfer": record.transfer_id,
                    "status": record.status_id,
                },
                "kv.role": record.role,
                "kv.direction": record.direction,
                "kv.backend": self._backend,
                "kv.rank": self._rank,
                "kv.prompt_tokens": req.prompt_len,
            }
        return record.metadata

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
            req = record.get_request()
            if record.direction == "send" and req is not None and not indexed:
                try:
                    self._transceiver.stop_send_terminal_outcome_observation(req)
                except _OBSERVATION_ERRORS as error:
                    # Only observational cleanup is discarded; native ownership is unchanged.
                    _profiler.warn_profiler_failure(
                        "trtllm::kv_transfer", "kv", "observation cleanup", error
                    )

    def _observation_active(self) -> bool:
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

    def _finish(self, record: _KvTransferRecord, outcome: SendTerminalOutcome) -> None:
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
                    except _OBSERVATION_ERRORS as error:
                        _profiler.warn_profiler_failure(
                            "trtllm::kv_transfer", "kv", "native outcome", error
                        )
                with _profiler.record_function_metadata_scope(
                    f"trtllm::kv_transfer_{outcome}", "kv", lambda: self._metadata(record)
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
        except _OBSERVATION_ERRORS as error:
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
            record.admission_uncertain = True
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

    def _submit(
        self,
        req: LlmRequest,
        direction: _Direction,
        submit: Callable[[LlmRequest], None],
        *,
        synchronous: bool = False,
    ) -> None:
        """Observe admission while preserving delegate results and original
        exceptions.
        """
        if not self._observation_active():
            return submit(req)
        existing = self._records.get((id(req), direction))
        if existing is not None:
            result = submit(req)
            # Successful retry restores the ordinary admitted-request lifetime.
            existing.request = req
            if existing.admission_uncertain:
                existing.cancel_requested = False
                existing.admission_uncertain = False
            if synchronous or req.state == LlmRequestState.DISAGG_TRANS_ERROR:
                self._observe_request_terminal(existing)
            return result
        try:
            continuation = not synchronous and self.is_transfer_continuation(
                req, send=direction == "send"
            )
        except _OBSERVATION_ERRORS as error:
            _profiler.warn_profiler_failure("trtllm::kv_transfer", "kv", "admission", error)
            continuation = False
        if continuation:
            return submit(req)
        try:
            record = self._register(req, direction)
        except _OBSERVATION_ERRORS as error:
            # Identity/accessor setup is observational; always perform admission.
            _profiler.warn_profiler_failure("trtllm::kv_transfer", "kv", "registration", error)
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

    def respond_and_send_async(self, req: LlmRequest) -> None:
        if not self._records and (
            torch.compiler.is_compiling() or not torch.autograd._profiler_enabled()
        ):
            return self._transceiver.respond_and_send_async(req)
        return self._submit(req, "send", self._transceiver.respond_and_send_async)

    def request_and_receive_async(self, req: LlmRequest) -> None:
        if not self._records and (
            torch.compiler.is_compiling() or not torch.autograd._profiler_enabled()
        ):
            return self._transceiver.request_and_receive_async(req)
        return self._submit(req, "recv", self._transceiver.request_and_receive_async)

    def request_and_receive_sync(self, req: LlmRequest) -> None:
        return self._submit(
            req, "recv", self._transceiver.request_and_receive_sync, synchronous=True
        )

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
            except _OBSERVATION_ERRORS as error:
                _profiler.warn_profiler_failure(
                    "trtllm::kv_transfer", "kv", "terminal ownership", error
                )
                return
            if owned is False or (not require_unowned and owned is not True):
                outcome: SendTerminalOutcome = (
                    "complete"
                    if req.state == LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
                    else "failed"
                )
                self._finish(record, outcome)

    def check_context_transfer_status(
        self,
        at_least_request_num: int | None,
        mark_complete: bool = False,
    ) -> CtxTransferStatus:
        """Return native context status and settle matching send observations
        once.
        """
        result = self._transceiver.check_context_transfer_status(
            at_least_request_num, mark_complete
        )
        if not self._observation_active() or not self._records:
            return result
        try:
            outcomes = self._transceiver.get_send_terminal_outcomes()
        except _OBSERVATION_ERRORS as error:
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
        return result

    def _cancellation_record(
        self, req: LlmRequest, direction: _Direction
    ) -> _KvTransferRecord | None:
        """A sibling can retire the shared receive, but a reused numeric ID cannot."""
        record = self._records.get((id(req), direction))
        if record is not None or direction == "send" or not self._records:
            return record
        try:
            group = getattr(req, "py_sequence_group", None)
            if group is not None and not self.receive_completion_uses_request_state:
                key = ("recv", self.status_request_id(req))
                with self._records_lock:
                    for candidate in self._records_by_status.get(key, {}).values():
                        first = candidate.get_request()
                        if (
                            not candidate.admission_uncertain
                            and getattr(first, "py_sequence_group", None) is group
                        ):
                            return candidate
        except _OBSERVATION_ERRORS as error:
            _profiler.warn_profiler_failure("trtllm::kv_transfer", "kv", "receive lookup", error)
        return None

    def check_gen_transfer_status(self, at_least_request_num: int | None) -> GenTransferStatus:
        """Return native generation status and preserve failed receive
        outcomes.
        """
        try:
            result = self._transceiver.check_gen_transfer_status(at_least_request_num)
        except BaseException:
            # A failed poll can have retired earlier receives without returning their ids.
            try:
                if self._observation_active():
                    for record in list(self._records.values()):
                        if record.direction == "recv":
                            try:
                                self._observe_request_terminal(record, require_unowned=True)
                            except BaseException:
                                # One failed observation must not strand later retired receives.
                                pass
            except BaseException:
                # Observational recovery must preserve the original delegate exception.
                pass
            raise
        if not self._observation_active() or not self._records:
            return result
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
        return result

    def check_gen_transfer_complete(self) -> bool:
        return self._transceiver.check_gen_transfer_complete()

    def reap_sync_receives(self) -> bool:
        retired = self._transceiver.reap_sync_receives()
        if self._records and self._observation_active() and retired:
            # The reaper reports progress without IDs. Other receives may still own pages.
            for record in list(self._records.values()):
                if record.direction == "recv":
                    self._observe_request_terminal(record, require_unowned=True)
        return retired

    def cancel_gen_logically(
        self,
        req: LlmRequest,
        ready: "torch.cuda.Event | None" = None,
        *,
        prior_failure: bool = False,
    ) -> ReceiveCancellation:
        return self._transceiver.cancel_gen_logically(req, ready, prior_failure=prior_failure)

    def has_cancelling_gen_pages(self) -> bool:
        return self._transceiver.has_cancelling_gen_pages()

    def supports_group_receive_cancellation(self) -> bool:
        return self._transceiver.supports_group_receive_cancellation()

    def supports_no_context_gen_cancellation(self, req: LlmRequest) -> bool:
        return self._transceiver.supports_no_context_gen_cancellation(req)

    def take_receive_cancellation_intents(self) -> dict[int, bool]:
        return self._transceiver.take_receive_cancellation_intents()

    def wake_gen_cancellation_poll(self) -> None:
        self._transceiver.wake_gen_cancellation_poll()

    def has_pending_gen_cancellation_vote(self) -> bool:
        return self._transceiver.has_pending_gen_cancellation_vote()

    def closed_gen_admission_ids(self) -> frozenset[int]:
        return self._transceiver.closed_gen_admission_ids()

    def cancel_request(self, req: LlmRequest) -> bool:
        """Delegate cancellation and settle only proven terminal
        observations.
        """
        cancelled = self._transceiver.cancel_request(req)
        native = isinstance(self._transceiver, BindKvCacheTransceiver)
        if native and self._receive_state_records:
            # Local refusal can still be followed by a peer's accepted cancellation.
            record = self._receive_state_records.get((id(req), "recv"))
            if record is not None:
                record.cancel_requested = True
        terminal = not (
            native
            and is_disagg_inflight_cancel_enabled()
            and self._transceiver.supports_inflight_request_cancellation()
        )
        if cancelled and terminal and self._observation_active():
            directions: tuple[_Direction, ...] = ("send", "recv")
            for direction in directions:
                record = self._cancellation_record(req, direction)
                if record is not None:
                    outcome: SendTerminalOutcome = "cancelled"
                    if direction == "send":
                        try:
                            outcome = self._transceiver.get_send_terminal_outcome(req) or outcome
                        except _OBSERVATION_ERRORS as error:
                            _profiler.warn_profiler_failure(
                                "trtllm::kv_transfer", "kv", "send cancellation outcome", error
                            )
                    elif record.receive_failed(req):
                        outcome = "failed"
                    self._finish(record, outcome)
        return cancelled

    def prepare_context_requests(self, requests: list[LlmRequest]) -> None:
        return self._transceiver.prepare_context_requests(requests)

    def get_disaggregated_params(self) -> dict[str, object]:
        return self._transceiver.get_disaggregated_params()

    def commit_blocks_for_reuse(self, req: LlmRequest) -> None:
        return self._transceiver.commit_blocks_for_reuse(req)

    def set_gen_deferred_receives(self, count: int) -> None:
        return self._transceiver.set_gen_deferred_receives(count)

    def get_data_transceiver_state(self) -> bytes:
        return self._transceiver.get_data_transceiver_state()

    def get_status_dump(self) -> str:
        return self._transceiver.get_status_dump()

    def set_execution_stream(self, stream: Any) -> bool:
        return self._transceiver.set_execution_stream(stream)

    def prepare_shutdown(self) -> None:
        return self._transceiver.prepare_shutdown()

    def shutdown(self) -> None:
        """Preserve ready outcomes and settle only authoritatively retired transfers."""
        outcomes: dict[int, SendTerminalOutcome] = {}
        pending_failures: set[int] = set()
        if self._records:
            try:
                outcomes = self._transceiver.get_send_terminal_outcomes()
                pending_failures = self._transceiver.get_pending_send_failures()
            except _OBSERVATION_ERRORS as error:
                _profiler.warn_profiler_failure(
                    "trtllm::kv_transfer", "kv", "shutdown send outcomes", error
                )
        result = self._transceiver.shutdown()
        for record in list(self._records.values()):
            outcome = outcomes.get(record.status_id) if record.direction == "send" else None
            if outcome is None:
                req = record.get_request()
                try:
                    owned = (
                        self._transceiver.transfer_resource_ownership(req)
                        if req is not None
                        else None
                    )
                except _OBSERVATION_ERRORS as error:
                    _profiler.warn_profiler_failure(
                        "trtllm::kv_transfer", "kv", "shutdown ownership", error
                    )
                    owned = None
                if owned is not False:
                    self._discard(record)
                    continue
                outcome = (
                    "failed"
                    if record.direction == "send" and record.status_id in pending_failures
                    else "cancelled"
                )
            self._finish(record, outcome)
        return result

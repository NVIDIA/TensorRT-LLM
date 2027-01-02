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

from __future__ import annotations

import heapq
import hmac
import math
import os
import queue
import secrets
import struct
import threading
import time
import weakref
from collections import Counter, OrderedDict, defaultdict
from collections.abc import Generator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import cached_property
from typing import (
    TYPE_CHECKING,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Set,
    Union,
    cast,
)

import msgpack
import numpy as np
import torch
import zmq

try:
    from cuda.bindings import runtime as cudart
except ImportError:
    from cuda import cudart

import tensorrt_llm.bindings
from tensorrt_llm import logger
from tensorrt_llm._torch.disaggregation import diagnostics as disagg_diagnostics
from tensorrt_llm._torch.disaggregation.base.agent import (
    BaseTransferAgent,
    MemoryDescs,
    MemoryType,
    RegMemoryDescs,
    TransferOp,
    TransferRequest,
    TransferStatus,
    use_pure_python_transfer_agent,
)
from tensorrt_llm._torch.disaggregation.base.transfer import (
    ReceiverBase,
    RxSessionBase,
    SenderBase,
    SessionArgsBase,
    SessionStatus,
    TxSessionBase,
    WaitResult,
    get_wire_request_id,
)
from tensorrt_llm._torch.disaggregation.lifecycle.retirement import (
    QuiescenceFatalEvent,
    RetirementDeadline,
    RetirementWatchdog,
)
from tensorrt_llm._torch.disaggregation.native import fabric_writer
from tensorrt_llm._torch.disaggregation.native.auxiliary import (
    AuxBuffer,
    build_aux_transfer_layout,
    get_non_empty_aux_indices,
)
from tensorrt_llm._torch.disaggregation.native.context_first_profile import (
    validate_context_first_peer,
)
from tensorrt_llm._torch.disaggregation.native.extent import Chunk
from tensorrt_llm._torch.disaggregation.native.kv_sleep import (
    SleepWriterTracker,
    writer_proof,
    writer_registration_ack,
)
from tensorrt_llm._torch.disaggregation.native.messenger import (
    ZMQMessenger,
    decode_message,
    receive_ready_replies,
)
from tensorrt_llm._torch.disaggregation.native.mixers.attention.peer import RingMapper
from tensorrt_llm._torch.disaggregation.native.ownership import (
    PhysicalOperationState as _PhysicalOperationState,  # noqa: F401 -- native diagnostic alias
)
from tensorrt_llm._torch.disaggregation.native.ownership import (
    ReceiveOperationOwner as _ReceiveOperationOwner,
)
from tensorrt_llm._torch.disaggregation.native.ownership import SendOperationOwner
from tensorrt_llm._torch.disaggregation.native.ownership import (
    TransferNotSubmittedError as _TransferNotSubmittedError,
)
from tensorrt_llm._torch.disaggregation.native.peer import PeerRegistrar
from tensorrt_llm._torch.disaggregation.native.perf_logger import PerfTimer, perf_log_manager
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo, validate_protocol_version
from tensorrt_llm._torch.disaggregation.native.registration import (
    PeerBindingRefresh,
    kv_refresh_fd_error,
    register_with_deadline,
)
from tensorrt_llm._torch.disaggregation.native.utils import get_local_ip
from tensorrt_llm._torch.disaggregation.nixl.agent import NixlTransferAgent
from tensorrt_llm._torch.disaggregation.resource.kv_extractor import KVRegionExtractorV1
from tensorrt_llm._torch.disaggregation.resource.page import CacheKind
from tensorrt_llm._torch.disaggregation.resource.utils import (
    get_physical_pool,
    get_unique_pool_memory_descs,
    is_standalone_draft_group,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm._utils import CUASSERT, nvtx_range
from tensorrt_llm.disaggregated_params import DisaggregatedParams, DisaggScheduleStyle
from tensorrt_llm.executor.logprobs import Logprob
from tensorrt_llm.inputs.prompt_embeds import prompt_embeds_transfer_identity
from tensorrt_llm.sampling_params import MAX_TOP_LOGPROBS

if TYPE_CHECKING:
    from tensorrt_llm._torch.disaggregation.base.agent import TransferStatus
    from tensorrt_llm._torch.disaggregation.nixl._agent_cpp import (
        BindingsNixlTransferAgent,
        BindingsNixlTransferStatus,
    )

AttentionTypeCpp = tensorrt_llm.bindings.internal.batch_manager.AttentionType
LlmRequestType = tensorrt_llm.bindings.internal.batch_manager.LlmRequestType

# Number of worker threads for KV transfer queues (default: 1)
KV_TRANSFER_NUM_THREADS = int(os.environ.get("TRTLLM_KV_TRANSFER_NUM_THREADS", "1"))

# Keep standalone TxSession waits responsive to cancellation even when callers
# do not configure a sender-future wait slice.
_FALLBACK_TX_WAIT_SLICE_S = 1.0
# Keep direct/standalone TxSession block-all waits finite when the caller omits
# an overall deadline. KvCacheTransceiverV2 requires a configured transfer
# timeout before it creates either sender or receiver sessions.
_FALLBACK_TX_OVERALL_TIMEOUT_S = 60.0
# Consecutive failed metadata loads for one peer before the local agent is rebuilt.
_PEER_LOAD_ATTEMPTS_BEFORE_RECOVERY = 3
_PEER_DISCONNECT_BACKOFF_INITIAL_S = 1.0
_PEER_DISCONNECT_BACKOFF_MAX_S = 60.0
_PEER_DISCONNECT_PROBE_HOLD_MULTIPLIER = 9.0
_PEER_INCOMPATIBILITY_RECHECK_S = 5.0
_NIXL_REMOTE_DISCONNECT_STATUS = "NIXL_ERR_REMOTE_DISCONNECT"
_RANK_INFO_AUTH_CONTEXT = b"trtllm-rank-info-request-v1\0"
_RANK_INFO_NONCE_BYTES = 32
_RANK_INFO_AUTH_TAG_BYTES = 32
_RANK_INFO_CHALLENGE_CACHE_SIZE = 4096
_RANK_INFO_CHALLENGE_TTL_S = 10.0


def _validate_rank_info_auth_key(key: Optional[bytes]) -> Optional[bytes]:
    if key is not None and (not isinstance(key, bytes) or not key):
        raise ValueError(
            "RankInfo authentication keys must be nonempty bytes when configured; "
            "use the same internal_request_auth_key on communicating peers"
        )
    return key


class RankInfoAuthenticationError(PermissionError):
    """A peer failed the native RankInfo authentication handshake."""


def _rank_info_auth_tag(auth_key: bytes, endpoint: str, nonce: bytes) -> bytes:
    return hmac.digest(
        auth_key,
        _RANK_INFO_AUTH_CONTEXT + endpoint.encode("utf-8") + b"\0" + nonce,
        "sha256",
    )


# Every REQUEST_DATA from a generation server on v1.3.0rc25 or a later release that still has
# the Python KV bounce buffer carries this key, so its presence identifies such a server.
# Requests from earlier releases also carry other retired keys, so they fail to decode instead.
_OLDER_RELEASE_REQUEST_KEY = "bounce_dst_base"


class OlderReleaseRequestError(ValueError):
    """REQUEST_DATA from a generation server running an older TensorRT-LLM release."""

    def __init__(self, req_info: RecvReqInfo):
        super().__init__(
            f"Failing request {req_info.unique_rid}: generation server {req_info.instance_name} "
            f"rank {req_info.instance_rank} runs an older TensorRT-LLM release. Context and "
            "generation servers must run the same release."
        )
        self.req_info = req_info


class _DestinationDrainUnproven(RuntimeError):
    """A failed bounce write may still have a remote scatter."""

    def __init__(self, detail: Optional[str], status: BindingsNixlTransferStatus) -> None:
        super().__init__(detail)
        self.status = status


class _RequestNotSent(RuntimeError):
    """No REQUEST_DATA reached the transport, so the writer was never asked."""


class ReceiveAdmissionFenced(RuntimeError):
    """The agent closed receive admission before this destination was published."""


def _ucx_peer_refresh_supported() -> bool:
    normalize_backend = getattr(NixlTransferAgent, "normalize_backend", None)
    return normalize_backend is not None and (
        normalize_backend(os.getenv("TRTLLM_NIXL_KVCACHE_BACKEND", "UCX")) == "UCX"
    )


def agent_recovery_supported(
    enforce_physical_ownership: bool, context_first_ownership: bool, agent_buffer_size_mb: int
) -> bool:
    """Whether the native, direct-transfer profile supports agent replacement."""
    return (
        _ucx_peer_refresh_supported()
        and not enforce_physical_ownership
        and not context_first_ownership
        and agent_buffer_size_mb == 0
        and not use_pure_python_transfer_agent()
        and getattr(NixlTransferAgent, "supports_handle_retirement", False)
    )


class _AgentOperationGate:
    """Serialize agent replacement with complete transfer-handle lifetimes."""

    def __init__(self):
        self._condition = threading.Condition()
        self._active_transfers = 0
        self._metadata_active = False
        self._metadata_waiters = 0

    @contextmanager
    def transfer(self):
        with self._condition:
            while self._metadata_active or self._metadata_waiters:
                self._condition.wait()
            self._active_transfers += 1
        try:
            yield
        finally:
            with self._condition:
                self._active_transfers -= 1
                self._condition.notify_all()

    @contextmanager
    def metadata(self):
        with self._condition:
            self._metadata_waiters += 1
            try:
                while self._metadata_active or self._active_transfers:
                    self._condition.wait()
                self._metadata_active = True
            finally:
                self._metadata_waiters -= 1
        try:
            yield
        finally:
            with self._condition:
                self._metadata_active = False
                self._condition.notify_all()


@dataclass
class RecvReqInfo:
    sender_req_id: int
    instance_name: str
    instance_rank: int
    # Positional pool slots per layer group (see Chunk): entry i is the
    # receiver's slot for block ordinal i, or -1 where it accepts nothing.
    block_ids_per_layer_groups: list[np.ndarray]
    unique_rid: int
    # Optional extra lower bound (block-aligned token offset) below which the
    # receiver accepts nothing, on top of the -1 holes already in its table.
    dst_start_token: Optional[int] = None
    aux_slot: Optional[int] = None
    slice_id: Optional[int] = None
    # Context-first receivers send REQUEST_DATA only after the context phase
    # produced the KV cache, so a TxSession must already exist (or have ended).
    context_first: bool = False
    wants_no_submission_result: bool = False
    # Single-use token the receiver minted for this writer; echoed in every
    # KV result. Carried as a separate REQUEST_DATA frame, not in to_bytes().
    kv_result_report_token: bytes = field(default=b"", repr=False, compare=False)
    # SHA-256 of the prompt_embeds identity of a generation_first receive whose
    # request carries prompt_embeds. The writer fails the transfer unless it
    # equals its own request's digest. Packed only when set.
    prompt_embeds_digest: Optional[bytes] = None
    kv_binding_version: int = 0
    # Set locally only after checking the intended writer in REQUEST_DATA.
    sleep_aware: bool = field(default=False, init=False, compare=False)

    def to_bytes(self) -> bytes:
        return msgpack.packb(
            {
                "sender_req_id": self.sender_req_id,
                "instance_name": self.instance_name,
                "instance_rank": self.instance_rank,
                "block_ids_per_layer_groups": [
                    arr.tobytes() for arr in self.block_ids_per_layer_groups
                ],
                "unique_rid": self.unique_rid,
                "dst_start_token": self.dst_start_token,
                "aux_slot": self.aux_slot,
                "slice_id": self.slice_id,
                "context_first": self.context_first,
                **(
                    {"kv_binding_version": self.kv_binding_version}
                    if self.kv_binding_version
                    else {}
                ),
                **({"wants_no_submission_result": True} if self.wants_no_submission_result else {}),
                **(
                    {"prompt_embeds_digest": self.prompt_embeds_digest}
                    if self.prompt_embeds_digest is not None
                    else {}
                ),
            }
        )

    @classmethod
    def from_bytes(cls, data: bytes) -> "RecvReqInfo":
        d = msgpack.unpackb(data, raw=False)
        d["block_ids_per_layer_groups"] = [
            np.frombuffer(b, dtype=np.int64).copy() for b in d["block_ids_per_layer_groups"]
        ]
        from_older_release = _OLDER_RELEASE_REQUEST_KEY in d
        d.pop(_OLDER_RELEASE_REQUEST_KEY, None)
        # The report token comes only from its own checked REQUEST_DATA frame.
        d.pop("kv_result_report_token", None)
        info = cls(**d)
        if from_older_release:
            raise OlderReleaseRequestError(info)
        return info


@dataclass
class ReadMeta:
    unique_rid: int
    slice_id: int
    target_ranks: Optional[List[int]] = None


class WriteMetaType(Enum):
    KV = "KV"
    AUX = "AUX"


@dataclass(frozen=True)
class _TransferGroup:
    src_memory_type: str
    dst_memory_type: str
    start: int
    stop: int


@dataclass(frozen=True)
class _TransferRequestGroup:
    requests: tuple[TransferRequest, ...]


class _TransferGroupStatus:
    """Retain every submitted write until the whole group has completed.

    An incomplete submission has no proof of quiescence, even if the handles
    returned before a submission error have completed.
    """

    def __init__(self) -> None:
        self.statuses: list[TransferStatus] = []
        self.submission_complete = False

    def is_completed(self) -> bool:
        return self.submission_complete and all(
            status.is_completed() is True for status in self.statuses
        )

    def wait(self) -> bool:
        completed = self.submission_complete
        for status in self.statuses:
            # Wait for every handle, including after another handle fails.
            completed = status.wait() and completed
        return completed

    def last_status_str(self) -> str:
        return "; ".join(
            getattr(status, "last_status_str", lambda: "<unavailable>")()
            for status in self.statuses
        )


@dataclass
class WriteMeta:
    task: KVSendTask | AuxSendTask
    expected_transfers: int
    peer_name: str
    peer_rank: int
    peer_endpoint: str
    unique_rid: int
    src_ptrs: np.ndarray  # dtype=np.int64
    dst_ptrs: np.ndarray  # dtype=np.int64
    sizes: np.ndarray  # dtype=np.int64
    dst_device_id: Optional[int] = None
    slice_id: Optional[int] = None
    # Peer task index; slice_id identifies the local sender task.
    receiver_slice_id: int = 0
    is_last_slice: bool = False
    meta_type: WriteMetaType = WriteMetaType.KV
    agent_generation: Optional[int] = None
    transfer_groups: tuple[_TransferGroup, ...] = ()
    kv_result_report_token: bytes = b""
    requires_destination_drain: bool = False
    sleep_aware: bool = False
    # Snapshot for this descriptor; a task's per-peer timer may be reused by a later dispatch.
    transfer_bytes: Optional[int] = None
    kv_binding_version: int = 0


def _capture_transfer_bytes(
    sizes: np.ndarray, timer: Optional[PerfTimer], peer_rank: int
) -> Optional[int]:
    """Share one payload-size measurement without enabling performance logging."""
    if timer is not None:
        transfer_bytes = int(sizes.sum())
        timer.record_transfer_sizes(peer_rank, transfer_bytes, int(sizes.size))
        return transfer_bytes
    with disagg_diagnostics.suppress_diagnostic_errors():
        return int(sizes.sum())
    return None


class MessageType:
    TERMINATION = b"TERMINATION"
    KV_AGENT_RESULT = b"KV_AGENT_RESULT"
    REQUEST_DATA = b"REQUEST_DATA"
    REQUEST_INSTANCE_INFO = b"REQUEST_INSTANCE_INFO"
    AUTHENTICATION_CHALLENGE = b"AUTHENTICATION_CHALLENGE"
    AUTHENTICATION_ERROR = b"AUTHENTICATION_ERROR"
    REGISTER_RANK_INFO = b"REGISTER_RANK_INFO"
    REGISTER_RANK_INFO_ACK = PeerBindingRefresh.ACK
    REGISTER_RANK_INFO_REFRESH_ACK = PeerBindingRefresh.REFRESH_ACK
    REGISTER_RANK_INFO_ERROR = b"REGISTER_RANK_INFO_ERROR"
    REGISTER_RANK_INFO_RETRYABLE_ERROR = b"REGISTER_RANK_INFO_RETRYABLE_ERROR"
    AUX_AGENT_RESULT = b"AUX_AGENT_RESULT"
    CANCEL_SESSION = b"CANCEL_SESSION"
    SESSION_QUIESCED = b"SESSION_QUIESCED"
    KV_WRITER_IDENTITY = b"KV_WRITER_IDENTITY"


class PeerIncompatibleError(ValueError):
    """A context peer failed the KV/recurrent-state layout compatibility check.

    Subclasses ValueError so existing ``except ValueError`` handlers still
    match, while letting dispatch_task catch peer incompatibility narrowly and
    fail only the requests targeting that peer instead of crashing the
    executor loop.
    """


class PeerRegistrationError(RuntimeError):
    """Context peer registration did not complete and can be retried."""


class TaskStatus(Enum):
    INIT = "INIT"
    TRANSFERRING = "TRANSFERRING"
    TRANSFERRED = "TRANSFERRED"
    ERROR = "ERROR"


@dataclass(frozen=True)
class _LogicalOutcome:
    """A committed delivery decision, independent of physical/report progress."""

    status: SessionStatus
    reason: str = ""
    by_peer: bool = False
    timed_out: bool = False


class _LogicalOutcomes:
    """Arbitrate task completion against session failure/cancellation at event time.

    A failed or cancelled session ends only pending tasks. Already committed
    results, including their original cause, never change. No task, request or
    backend handle is retained here: memory ownership remains a separate concern.
    """

    def __init__(self, retirement: Optional[RetirementDeadline] = None) -> None:
        self._lock = threading.Lock() if retirement is None else retirement.lock
        self._retirement = retirement
        self._terminal: Optional[_LogicalOutcome] = None
        self._results: list[Optional[_LogicalOutcome]] = []
        self._sealed = False
        if retirement is not None:
            retirement.bind_timeout_outcome(self._timeout_locked)

    def _timeout_locked(self) -> None:
        """Commit timeout metadata without entering session, backend or CUDA code."""
        self._end_locked(
            _LogicalOutcome(SessionStatus.ERROR, reason="KV transfer timed out", timed_out=True)
        )

    def _end_locked(self, outcome: _LogicalOutcome) -> None:
        """End pending results once, preserving every previously committed outcome."""
        if self._terminal is None:
            self._terminal = outcome
            for index, result in enumerate(self._results):
                if result is None:
                    self._results[index] = outcome

    @property
    def terminal(self) -> Optional[_LogicalOutcome]:
        """Return the stable terminal decision, including an elapsed request timeout."""
        with self._lock:
            if self._retirement is not None:
                self._retirement.check()
            return self._terminal

    def add_task(self) -> int:
        with self._lock:
            if self._sealed:
                raise RuntimeError("transfer session already registered its final piece")
            index = len(self._results)
            self._results.append(self._terminal)
            return index

    def seal(self) -> None:
        """Declare that every expected KV and AUX result has been registered."""
        with self._lock:
            self._sealed = True
            self._complete_session_locked()

    def _complete_session_locked(self) -> None:
        if (
            self._retirement is not None
            and self._sealed
            and self._results
            and all(
                result is not None and result.status is SessionStatus.TRANSFERRED
                for result in self._results
            )
        ):
            self._retirement.complete_pieces()

    def get(self, index: int) -> Optional[_LogicalOutcome]:
        with self._lock:
            if self._retirement is not None:
                self._retirement.check()
            return self._results[index]

    def complete(self, index: int) -> None:
        with self._lock:
            if self._retirement is not None:
                self._retirement.check()
            if self._results[index] is None:
                self._results[index] = _LogicalOutcome(SessionStatus.TRANSFERRED)
            self._complete_session_locked()

    def fail(self, error: Exception) -> None:
        self._end(_LogicalOutcome(SessionStatus.ERROR, reason=str(error)))

    def timeout(self) -> None:
        """Commit an expired blocking wait without changing physical ownership."""
        self._end(
            _LogicalOutcome(SessionStatus.ERROR, reason="KV transfer timed out", timed_out=True)
        )

    def cancel(self, by_peer: bool) -> None:
        self._end(_LogicalOutcome(SessionStatus.CANCELLED, by_peer=by_peer))

    @property
    def failed(self) -> bool:
        """Whether the first terminal decision was a failure; a later cancel does not change it."""
        with self._lock:
            return self._terminal is not None and self._terminal.status is SessionStatus.ERROR

    def _end(self, outcome: _LogicalOutcome) -> None:
        with self._lock:
            if self._retirement is not None:
                self._retirement.check()
            if self._terminal is not None:
                return
            self._end_locked(outcome)
            if self._retirement is not None:
                self._retirement.request_drain(outcome.reason or outcome.status.value)


class _LogicalTask:
    def __init__(self) -> None:
        self._logical_outcomes = _LogicalOutcomes()
        self._logical_index = self._logical_outcomes.add_task()
        self._retirement: Optional[RetirementDeadline] = None
        self._enforce_physical_ownership: bool | None = None

    def bind_logical_outcomes(self, outcomes: _LogicalOutcomes) -> None:
        """Join the session before this task is exposed to a worker or caller."""
        self._logical_outcomes = outcomes
        self._logical_index = outcomes.add_task()
        self._retirement = outcomes._retirement

    @property
    def logical_outcome(self) -> Optional[_LogicalOutcome]:
        return self._logical_outcomes.get(self._logical_index)


class AgentResult(Enum):
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    IN_DOUBT = "IN_DOUBT"
    FAILED_QUIESCED = "FAILED_QUIESCED"
    NOT_SUBMITTED = "NOT_SUBMITTED"


# KV_AGENT_RESULT is [type, frame]; the frame is one binary struct carrying instance_rank,
# unique_rid, slice_id, is_last, status and transfer_size.
_KV_RESULT_FRAME = struct.Struct("<qqq?Bq")
# Per-writer KV result report token length.
_KV_RESULT_REPORT_TOKEN_BYTES = 16
_AGENT_RESULT_CODE = {
    AgentResult.SUCCESS: 0,
    AgentResult.FAILED: 1,
    AgentResult.IN_DOUBT: 2,
    AgentResult.FAILED_QUIESCED: 3,
    AgentResult.NOT_SUBMITTED: 4,
}
_AGENT_RESULT_BY_CODE = {
    0: AgentResult.SUCCESS,
    1: AgentResult.FAILED,
    2: AgentResult.IN_DOUBT,
    3: AgentResult.FAILED_QUIESCED,
    4: AgentResult.NOT_SUBMITTED,
}


def _check_kv_result_report_token(token: bytes) -> bytes:
    if not isinstance(token, bytes) or len(token) != _KV_RESULT_REPORT_TOKEN_BYTES:
        raise ValueError(f"KV result report token must be {_KV_RESULT_REPORT_TOKEN_BYTES} bytes")
    return token


def _make_kv_result_msg(
    instance_rank,
    unique_rid,
    slice_id,
    is_last_slice,
    agent_result,
    *,
    kv_result_report_token: bytes,
    transfer_size=0,
):
    """Build a KV_AGENT_RESULT message. ALL result sends (success AND failed/cancelled) must go
    through this single binary frame so the receiver's _KV_RESULT_FRAME.unpack never hits a stale
    ascii payload (which would fail to decode and leave the RX task stuck forever). The writer
    echoes the report token the receiver handed it, so a forged result is dropped."""
    return [
        MessageType.KV_AGENT_RESULT,
        _KV_RESULT_FRAME.pack(
            int(instance_rank),
            int(unique_rid),
            int(slice_id),
            bool(is_last_slice),
            _AGENT_RESULT_CODE[agent_result],
            int(transfer_size),
        ),
        bytes(kv_result_report_token),
    ]


def _make_aux_result_msg(
    instance_rank: int,
    unique_rid: int,
    result: AgentResult,
    *,
    kv_result_report_token: bytes,
    first_gen_log_probs: Optional[bytes] = None,
) -> list[bytes]:
    """Build an AUX_AGENT_RESULT message.

    The writer echoes the KV report token the receiver handed it, so a forged
    auxiliary result is dropped like a forged KV result. A SUCCESS may append
    the packed first-token logprobs (``_pack_first_gen_log_probs``).
    """
    message = [
        MessageType.AUX_AGENT_RESULT,
        str(instance_rank).encode("ascii"),
        str(unique_rid).encode("ascii"),
        result.value.encode("ascii"),
        bytes(kv_result_report_token),
    ]
    if first_gen_log_probs is not None:
        message.append(first_gen_log_probs)
    return message


# The sampled token plus at most MAX_TOP_LOGPROBS top tokens, each a
# (token, logprob, rank) triple of a few msgpack bytes.
_MAX_FIRST_GEN_LOG_PROBS_ENTRIES = MAX_TOP_LOGPROBS + 1
_MAX_FIRST_GEN_LOG_PROBS_FRAME_BYTES = 32 * _MAX_FIRST_GEN_LOG_PROBS_ENTRIES


def _pack_first_gen_log_probs(request: LlmRequest) -> Optional[bytes]:
    """Pack the logprobs of ``request``'s first generated token, or None without them.

    A float is the simple format; otherwise a list of (token, logprob, rank)
    triples in the order the sampler stored them, sampled token first.
    """
    log_probs = request.py_result.log_probs
    if not isinstance(log_probs, list) or len(log_probs) != 1 or not log_probs[0]:
        return None
    entry = log_probs[0][0]
    if isinstance(entry, dict):
        payload = [[int(token), float(lp.logprob), lp.rank] for token, lp in entry.items()]
    else:
        payload = float(entry)
    return msgpack.packb(payload)


def _unpack_first_gen_log_probs(frame: bytes) -> list:
    """Restore ``DisaggregatedParams.first_gen_log_probs`` from a packed frame.

    Raises:
        ValueError: The frame is oversized or malformed.
    """
    if len(frame) > _MAX_FIRST_GEN_LOG_PROBS_FRAME_BYTES:
        raise ValueError(f"first-token logprobs frame of {len(frame)} bytes is too large")
    payload = msgpack.unpackb(frame, raw=False)
    # A logprob may be -inf, never NaN or +inf.
    if isinstance(payload, float):
        if math.isnan(payload) or payload == math.inf:
            raise ValueError("malformed first-token logprob")
        return [payload]
    if not isinstance(payload, list) or not 0 < len(payload) <= _MAX_FIRST_GEN_LOG_PROBS_ENTRIES:
        raise ValueError("malformed first-token logprobs frame")
    entry = {}
    for token, logprob, rank in payload:
        if (
            type(token) is not int
            or token < 0
            or token in entry
            or type(logprob) not in (int, float)
            or math.isnan(logprob)
            or logprob == math.inf
            or not (rank is None or type(rank) is int)
        ):
            raise ValueError("malformed first-token logprobs entry")
        entry[token] = Logprob(float(logprob), rank)
    return [entry]


def _expired_oldest_first(
    entries: dict, now: float, ttl_s: float, extensions: dict[int, tuple[float, float]]
) -> list:
    """Sweep the oldest records without blocking shorter deadlines behind a long one."""
    expired = []
    deferred = []
    for key, value in entries.items():
        recorded_at = value[0] if isinstance(value, tuple) else value
        if now - recorded_at <= ttl_s:
            break
        rid = key[0] if isinstance(key, tuple) else key
        if rid in extensions:
            deferred.append(key)
        else:
            expired.append(key)
    # Recheck extended records after the current batch reaches its normal TTL.
    for key in deferred:
        entries[key] = entries.pop(key)
    return expired


def _reserve_native_write(session: Optional["TxSession"], task: "SendTaskBase", peer: int) -> None:
    """Serialize fallback and fabric write admission with the retirement vote."""
    with session.lock if session is not None else nullcontext():
        if session is not None and (
            session._closed or session._routed_cancelled or session.has_failed()
        ):
            raise _TransferNotSubmittedError("NIXL transfer session is closed, fenced or failed")
        _admit_kv_write_locked(session, task, peer)
        with task.lock:
            task._native_inflight += 1


def _admit_kv_write_locked(session: Optional["TxSession"], task: "SendTaskBase", peer: int) -> None:
    """Admit a KV write to ``peer``; the caller holds ``session.lock``.

    Raises:
        _TransferNotSubmittedError: ``peer`` was already told that no further
            KV write reaches its destination.
    """
    writing = getattr(session, "_kv_writing_peer_ranks", None)
    if writing is None or not isinstance(task, KVSendTask):
        return
    if peer in session._kv_settled_peer_ranks:
        raise _TransferNotSubmittedError("NIXL destination already settled for this peer")
    writing.add(peer)


def _withdraw_kv_write_locked(session: Optional["TxSession"], task: "SendTaskBase", peer: int):
    """Undo ``_admit_kv_write_locked`` for a write that never reached the backend.

    The caller holds ``session.lock``.
    """
    writing = getattr(session, "_kv_writing_peer_ranks", None)
    if writing is not None and isinstance(task, KVSendTask):
        writing.discard(peer)


def _retire_unreleased_statuses(
    statuses: list[tuple[BindingsNixlTransferStatus, "SendTaskBase", int, threading.Event]],
) -> None:
    """Return the in-flight reservations of handles whose agent was shut down."""
    for _status, task, _peer_rank, retired in statuses:
        with task.lock:
            task._native_inflight -= 1
        retired.set()
    statuses.clear()


@dataclass
class _PendingSettlement:
    write_meta: WriteMeta
    initial_report: Optional[list[bytes]]
    backend_done: bool = False
    report_error_logged: bool = False
    bounce_status: Optional[BindingsNixlTransferStatus] = None
    session: Optional["TxSession"] = None


class SendTaskBase(_LogicalTask):
    def __init__(self, params: DisaggregatedParams):
        super().__init__()
        self.status = TaskStatus.INIT
        self._event = threading.Event()
        self._exception: Optional[Exception] = None
        self.lock = threading.Lock()
        self._params = params
        self._unique_rid: Optional[int] = params.disagg_request_id
        self._perf_timer = PerfTimer() if perf_log_manager.enabled else None
        self._physical_owner = SendOperationOwner()
        self._native_inflight = 0
        # Preserve the task's diagnostic view of its owner's exact roots.
        self._physical_operations = self._physical_owner._physical_operations

    def bind_logical_outcomes(self, outcomes: _LogicalOutcomes) -> None:
        """Bind session outcome and deadline before exposing the task to workers.

        Args:
            outcomes: The session's stable logical-result arbiter.
        """
        super().bind_logical_outcomes(outcomes)
        self._physical_owner.bind_retirement(self._retirement)

    def fail(self, exc: Exception) -> None:
        self._logical_outcomes.fail(exc)
        self._exception = exc
        self.status = TaskStatus.ERROR
        self._event.set()

    def complete(self) -> None:
        self._logical_outcomes.complete(self._logical_index)
        self.status = TaskStatus.TRANSFERRED
        self._event.set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Block until terminal state. Returns True if done, False on timeout."""
        return self._event.wait(timeout=timeout)

    @property
    def is_done(self) -> bool:
        return self._event.is_set()

    def begin_physical_operation(self, peer_rank: int) -> bool:
        """Admit a participant once in the native physical owner."""
        return self._physical_owner.begin_physical_operation(peer_rank)

    def begin_backend_submission(self, peer_rank: int, request: TransferRequest) -> None:
        """Root the request before the native backend submission escapes."""
        self._physical_owner.begin_backend_submission(peer_rank, request)

    def record_backend_submission(self, peer_rank: int, status: TransferStatus) -> None:
        """Retain the exact status returned by the native backend."""
        self._physical_owner.record_backend_submission(peer_rank, status)

    def mark_physical_operation_in_doubt(self, peer_rank: int) -> None:
        """Retain ambiguous access independently of the logical outcome."""
        self._physical_owner.mark_physical_operation_in_doubt(peer_rank)

    def retire_unsubmitted_physical_operation(self, peer_rank: int) -> None:
        """Record that a participant never submitted a backend operation."""
        self._physical_owner.retire_unsubmitted_physical_operation(peer_rank)

    def retire_backend_done_physical_operation(self, peer_rank: int) -> bool:
        """Settle backend-defined completion through the common deadline arbiter."""
        return self._physical_owner.retire_backend_done_physical_operation(peer_rank)

    def poll_in_doubt_physical_operation(self, peer_rank: int) -> bool:
        """Query and settle only the exact retained ambiguous operation."""
        return self._physical_owner.poll_in_doubt_physical_operation(peer_rank)

    def has_started_physical_operation(self, peer_rank: int) -> bool:
        """Whether this task has admitted the participant."""
        return self._physical_owner.has_started_physical_operation(peer_rank)

    @property
    def resources_drained(self) -> bool:
        """Whether operation evidence and the session deadline permit retirement."""
        return self._physical_owner.resources_drained

    def print_perf_info(self, peer_rank: int, instance_name: str, instance_rank: int):
        if self._perf_timer is None:
            return
        perf_log_manager.log_task_perf(
            type(self).__name__,
            self._unique_rid,
            peer_rank,
            instance_name,
            instance_rank,
            self._perf_timer,
        )


class AuxSendTask(SendTaskBase):
    def __init__(self, params: DisaggregatedParams, slot: Optional[int]):
        super().__init__(params)
        self._slot = slot
        self._transfer_count = 0


class KVSendTask(SendTaskBase):
    def __init__(
        self,
        chunk: Chunk,
        params: DisaggregatedParams,
        slice_id: int,
        prompt_len: Optional[int] = None,
    ):
        super().__init__(params)
        self.slice_id = slice_id
        self.transferred_count = 0
        self.expected_transfers = 0
        self._chunk = chunk
        self._prompt_len = prompt_len

    @property
    def reports_outstanding(self) -> bool:
        """Whether any of this piece's writes has still to finish.

        One peer failing ends the task while the writes to its siblings run on, so the task's own
        status cannot answer this. Zero expected means nothing was ever submitted.
        """
        return self.transferred_count < self.expected_transfers


@dataclass(frozen=True)
class _SessionQuiescence:
    """A FIFO marker for one cancelled request's no-future-access acknowledgment."""

    unique_rid: int
    peer_rank: int
    endpoint: Optional[str]
    token: bytes | None = None


# Sender.shutdown with the fabric writer: how long send workers still inside a fabric job get to
# finish after the writer drained before the process fail-stops.
_SENDER_FABRIC_WORKER_DRAIN_S = 60.0
_SLEEP_DRAIN_TIMEOUT_S = 5.0
_DEALER_REAP_INTERVAL_S = 0.25


class _ResultDealer(ZMQMessenger):
    """Per-worker socket whose results can be interrupted during sleep or shutdown."""

    def __init__(self, endpoint: str, should_retry: Callable[[], bool]) -> None:
        super().__init__(mode="DEALER", endpoint=endpoint)
        self._should_retry = should_retry

    def send(self, messages: list[bytes], recipient: Optional[bytes] = None) -> None:
        self.send_interruptible(messages, should_retry=self._should_retry)


class Sender(SenderBase):
    _fence_unless_receiving: Callable[[Callable[[], None]], bool]

    # Time-to-live for orphaned RecvReqInfo entries (seconds).
    # In gen-first ADP broadcast, non-assigned DP ranks accumulate
    # RecvReqInfo that never gets consumed.  Entries older than this
    # are evicted during periodic sweeps.
    _STALE_REQ_INFO_TTL_S = 120.0
    # How long a cleared TxSession's id is remembered. A generation peer can ask for its KV
    # long after the context side gave up on it (its request may wait in the generation queue
    # for minutes), so this outlives the stale-request-info TTL.
    _RETIRED_SESSION_TTL_S = 600.0
    _MAX_DEFERRED_RESULTS = 4096
    _publication_timeout_s = 0.0
    # Fabric batch writer (native/fabric_writer.py); None = transfer agent only.
    _fabric = None
    _sleep_fenced = False

    def __init__(
        self,
        peer_registrar: PeerRegistrar,
        agent: BaseTransferAgent,
        enforce_physical_ownership: bool = False,
        retirement_watchdog: Optional[RetirementWatchdog] = None,
        context_first_ownership: bool = False,
        rank_info_auth_key: bytes | None = None,
    ) -> None:
        self._rank_info_auth_key = _validate_rank_info_auth_key(rank_info_auth_key)
        self._registrar = peer_registrar
        self._device_id = peer_registrar.self_rank_info.device_id
        self._agent = agent
        self._enforce_physical_ownership = enforce_physical_ownership
        self._context_first_ownership = context_first_ownership
        self._retirement_watchdog = retirement_watchdog
        self._peer_requests: dict = {}
        self._peer_requests_timestamps: dict[int, float] = {}  # unique_rid -> insert time
        self._peer_requests_lock = threading.Lock()
        # The executor's lock-free idle check can race the listener's first publication.
        self._peer_timeouts = {}
        self._extended_deadlines = {}
        self._deadline_heap = []
        self._messenger = ZMQMessenger(mode="ROUTER")
        self._dealers = {}  # used by listener thread only (single-threaded path)
        self._thread_local = threading.local()  # per-thread DEALER cache for worker threads
        self._sessions = {}  # unique_rid -> TxSession
        self._sessions_lock = threading.Lock()  # Protects _sessions and _pre_cancelled_rids
        # unique_rid -> whether the peer asked, for cancels that arrive before the session exists.
        # Who asked is not recoverable from the id alone, and the two differ: a peer's cancel is a
        # transfer error, our own side's is an ordinary end.
        # Ownership mode also fences existing sessions: keep one entry per
        # cancelled immutable ID until Sender teardown, not merely metadata TTL.
        self._pre_cancelled_rids: dict[int, bool] = {}
        self._pending_session_quiescence: set[_SessionQuiescence] = set()
        self._routed_cancels: dict[int, float] = {}
        self._expired_bounce_requests: dict[
            tuple[int, int, bytes | None, bytes], tuple[float, list[bytes]]
        ] = {}
        # Fences for unclaimed publications evicted by the idle sweep or sleep.
        # Explicit cancellation takes over the fence without an expiry.
        self._expired_publication_fences: dict[int, float] = {}
        self._quiescence_closed = False
        # Sessions already cleared (completed, failed, cancelled or
        # timed out), oldest first. A REQUEST_DATA for one of them must be answered FAILED:
        # parking it as an early generation-first request would leave the peer's receive
        # unresolved for good. Protected by _sessions_lock.
        # An empty publication cohort needs only its timestamp. A cohort that
        # spans fewer than 64 ranks is its lowest rank plus a mask relative to
        # it, while sparse ranks do not grow the mask.
        self._retired_rids: dict[
            int, float | tuple[float, int, int] | tuple[float, frozenset[int]]
        ] = {}
        self._shutdown = False
        self._shutdown_requested = False
        self._instance_rank = self._registrar.self_rank_info.instance_rank
        # Guards concurrent add() from the listener thread.
        self._loaded_remote_agents: set[str] = set()
        self._loaded_remote_agents_lock = threading.Lock()
        self._agent_operation_gate = _AgentOperationGate()
        self._agent_generation = 0
        self._agent_failed = False
        self._admission_lock = threading.Lock()
        self._recovery_fatal_callback: Optional[Callable[[QuiescenceFatalEvent], None]] = None
        self._retirement_timeout_s = _FALLBACK_TX_OVERALL_TIMEOUT_S
        self._recover_agent: Optional[Callable[[int], None]] = None
        self._remote_agent_descriptors: dict[str, bytes] = {}
        self._peer_kv_bindings = PeerBindingRefresh()
        self._deferred_remote_agents: dict[str, tuple[bytes, float]] = {}
        self._peer_load_failures: dict[str, int] = {}
        # Peer name -> descriptor whose failed loads already rebuilt the agent once.
        self._peer_rebuild_descriptors: dict[str, bytes] = {}
        self._peer_disconnect_failures: dict[str, int] = {}
        self._peer_disconnect_heard_seq: dict[str, int] = {}
        self._peer_heard_seq: dict[str, int] = {}
        self._peer_instance_names: dict[str, str] = {}
        self._peer_probing: set[str] = set()
        self._instance_probing: set[str] = set()
        self._instance_disconnect_failures: dict[str, int] = {}
        self._instance_probe_hold_until: dict[str, float] = {}
        self._fenced_probe_statuses: dict[int, tuple[str, list[bool]]] = {}
        self._peer_transfer_counts: dict[str, int] = {}
        self._peer_refresh_enabled = (
            _ucx_peer_refresh_supported()
            and not enforce_physical_ownership
            and not context_first_ownership
            and getattr(agent, "supports_handle_retirement", False) is True
        )
        self._unreleased_statuses: list[
            tuple[BindingsNixlTransferStatus, SendTaskBase, int, threading.Event]
        ] = []
        self._ownership_poisoned: Optional[Exception] = None
        self._ownership_poison_lock = (
            threading.Lock() if retirement_watchdog is None else retirement_watchdog.lock
        )
        # Copy-engine writes into peers' imported KV pools (None = transfer agent only).
        self._fabric = fabric_writer.FabricWriter.create(agent, self._device_id)
        # Idents of the send workers inside a fabric job, its wait or its transfer-agent fallback.
        self._fabric_job_threads: Set[int] = set()
        self._num_threads = KV_TRANSFER_NUM_THREADS
        self._send_task_queues: List[queue.Queue] = [
            queue.Queue() for _ in range(self._num_threads)
        ]
        # Each dictionary belongs to its worker, preserving that peer stream's
        # result ordering and ZMQ socket affinity even after the first failure.
        self._pending_settlements: list[dict[tuple[SendTaskBase, int], _PendingSettlement]] = [
            {} for _ in range(self._num_threads)
        ]
        self._worker_threads: List[threading.Thread] = [
            threading.Thread(target=self._process_task_queue, args=(i,), daemon=True)
            for i in range(self._num_threads)
        ]

        self._start_listener()
        for t in self._worker_threads:
            t.start()
        logger.info(
            f"Sender init end with endpoint: {self._messenger.endpoint},"
            f" {self._num_threads} worker thread(s)"
        )

    @property
    def endpoint(self):
        return self._messenger.endpoint

    def ownership_enabled(self, context_first: bool) -> bool:
        """Select ownership without changing unqualified request workflows.

        Args:
            context_first: Whether the request uses context-first scheduling.

        Returns:
            Whether this request uses physical ownership enforcement.
        """
        return getattr(self, "_enforce_physical_ownership", False) or (
            getattr(self, "_context_first_ownership", False) and context_first
        )

    @staticmethod
    def _unclaimed_is_terminal(sender: "Sender", info: RecvReqInfo) -> bool:
        """An unassigned attention-DP rank cannot fail the selected group's receive."""
        if info.context_first:
            return True
        rank_info = getattr(getattr(sender, "_registrar", None), "self_rank_info", None)
        return rank_info is not None and getattr(rank_info, "dp_size", None) == 1

    @staticmethod
    def _failure_includes_aux(info: RecvReqInfo) -> bool:
        return not info.context_first and info.aux_slot is not None and info.slice_id == 0

    def _owns_task(self, task: SendTaskBase) -> bool:
        """Read the immutable session selection, including standalone task callers.

        Args:
            task: Piece whose session selected its ownership policy.

        Returns:
            Whether the piece requires protected submission and settlement.
        """
        selected = task._enforce_physical_ownership
        if selected is not None:
            return selected
        if not getattr(self, "_context_first_ownership", False):
            return self._enforce_physical_ownership
        return self.ownership_enabled(
            task._params.schedule_style == DisaggScheduleStyle.CONTEXT_FIRST
        )

    def _add_req_info(self, unique_rid: int, instance_rank: int, req_info: RecvReqInfo):
        with self._peer_requests_lock:
            if unique_rid not in self._peer_requests:
                self._peer_requests[unique_rid] = {}
                self._peer_requests_timestamps[unique_rid] = time.monotonic()
            self._peer_requests[unique_rid][instance_rank] = req_info

    def _is_req_ready(self, unique_rid: int, expected_count: int) -> bool:
        with self._peer_requests_lock:
            requests = self._peer_requests.get(unique_rid)
            if not requests:
                return False
            return len(requests) == expected_count

    def _get_req_info(self, unique_rid: Optional[int]) -> Optional[dict]:
        with self._peer_requests_lock:
            return self._peer_requests.get(unique_rid)

    def _get_first_req_info(self, unique_rid: Optional[int]) -> Optional[RecvReqInfo]:
        with self._peer_requests_lock:
            reqs = self._peer_requests.get(unique_rid)
            if not reqs:
                return None
            return next(iter(reqs.values()))

    def _remove_req_info(self, unique_rid: int):
        with self._peer_requests_lock:
            self._peer_requests.pop(unique_rid, None)
            self._peer_requests_timestamps.pop(unique_rid, None)

    @property
    def _publication_ttl_s(self) -> float:
        return max(self._STALE_REQ_INFO_TTL_S, self._publication_timeout_s)

    @property
    def _retirement_ttl_s(self) -> float:
        # GEN may first ask for replay at its receive deadline. Allow another
        # transfer budget for cancellation and keep the matching fences as long.
        return max(self._RETIRED_SESSION_TTL_S, 2 * self._publication_timeout_s)

    @cached_property
    def _peer_timeouts(self) -> dict[str, float]:
        return {}

    @cached_property
    def _extended_deadlines(self) -> dict[int, tuple[float, float]]:
        # Request ID -> absolute publication and cancellation deadlines.
        return {}

    @cached_property
    def _deadline_heap(self) -> list[tuple[float, int]]:
        return []

    def _record_receive_budget(self, rid: int, agent_name: str) -> None:
        timeout = self._peer_timeouts.get(agent_name)
        if timeout is None:
            return
        with self._sessions_lock:
            now = time.monotonic()
            publication = now + timeout
            expiry = now + 2 * timeout
            previous = self._extended_deadlines.get(rid)
            if previous is None or previous[1] < expiry:
                self._extended_deadlines[rid] = (publication, expiry)
                if previous is None:
                    heapq.heappush(self._deadline_heap, (expiry, rid))

    def sweep_stale_req_infos(
        self,
        prefilling: set[int] | None = None,
        is_queued: Callable[[int], bool] | None = None,
    ) -> None:
        """Evict RecvReqInfo entries that have no matching TxSession and exceed the TTL.

        Called from the executor's context-status poll. With gen-first ADP
        broadcast, non-assigned DP ranks accumulate entries that are never
        consumed; this sweep prevents unbounded growth.

        A context-first entry that no TxSession claimed within the TTL never will
        be (the session already ended, or the receiver names a request this rank
        never had), so its receiver is told that the transfer failed instead of
        waiting for data that will not arrive.
        """
        now = time.monotonic()
        with self._sessions_lock:
            extensions = self._extended_deadlines
            while self._deadline_heap and self._deadline_heap[0][0] < now:
                _, rid = heapq.heappop(self._deadline_heap)
                expiry = extensions[rid][1]
                if expiry < now:
                    del extensions[rid]
                else:
                    heapq.heappush(self._deadline_heap, (expiry, rid))
            expired = _expired_oldest_first(
                self._retired_rids, now, self._retirement_ttl_s, extensions
            )
            routed = getattr(self, "_routed_cancels", {})
            expired_routed = _expired_oldest_first(routed, now, self._retirement_ttl_s, extensions)
            candidate_fences = getattr(self, "_expired_publication_fences", {})
            expired_candidates = _expired_oldest_first(
                candidate_fences, now, self._retirement_ttl_s, extensions
            )
            pending_rids = (
                {marker.unique_rid for marker in getattr(self, "_pending_session_quiescence", ())}
                if expired or expired_routed or expired_candidates
                else set()
            )
            for rid in expired_routed:
                if (
                    rid not in pending_rids
                    and rid not in self._sessions
                    and rid not in self._retired_rids
                ):
                    # The pre-cancel record still fences a late session or publication.
                    routed.pop(rid, None)
            for rid in expired_candidates:
                if rid in pending_rids:
                    continue
                if rid in self._sessions or rid in self._retired_rids:
                    # The session's own retirement bounds this fence.
                    del candidate_fences[rid]
                    continue
                with self._peer_requests_lock:
                    if rid in self._peer_requests:
                        continue
                del candidate_fences[rid]
                routed.pop(rid, None)
                self._pre_cancelled_rids.pop(rid, None)
            proofs = getattr(self, "_expired_bounce_requests", {})
            for key in _expired_oldest_first(proofs, now, self._retirement_ttl_s, extensions):
                del proofs[key]
            for rid in expired:
                if rid in pending_rids:
                    continue
                del self._retired_rids[rid]
                if rid in getattr(self, "_routed_cancels", ()):
                    self._routed_cancels.pop(rid, None)
                    self._pre_cancelled_rids.pop(rid, None)
        ttl_s = self._publication_ttl_s
        with self._peer_requests_lock:
            stale_rids = [
                rid
                for rid, ts in self._peer_requests_timestamps.items()
                if now - ts > ttl_s
                and (rid not in extensions or now > extensions[rid][0])
                and (not prefilling or rid not in prefilling)
                and (is_queued is None or not is_queued(rid))
            ]
        if not stale_rids:
            return
        orphaned_infos: list[RecvReqInfo] = []
        bounce_infos: list[RecvReqInfo] = []
        for rid in stale_rids:
            with self._sessions_lock, self._peer_requests_lock:
                if rid not in self._sessions and rid in self._peer_requests:
                    req_info_map = self._peer_requests.pop(rid)
                    self._peer_requests_timestamps.pop(rid, None)
                    for info in req_info_map.values():
                        if (
                            getattr(info, "wants_no_submission_result", False)
                            and rid not in self._retired_rids
                        ):
                            self._fence_unused_publication_locked(rid, now)
                            bounce_infos.append(info)
                            continue
                        if info.context_first:
                            orphaned_infos.append(info)
                    logger.debug(f"Swept stale RecvReqInfo for rid={rid}")
        for info in orphaned_infos:
            self._fail_orphaned_receiver(info)
        for info in bounce_infos:
            self._send_no_submission(info, terminal=Sender._unclaimed_is_terminal(self, info))

    def _fence_unused_publication_locked(self, rid: int, now: float) -> None:
        """Fence an unclaimed destination under the session and peer request locks."""
        if rid not in self._pre_cancelled_rids:
            self._expired_publication_fences[rid] = now
        self._pre_cancelled_rids.setdefault(rid, True)
        self._routed_cancels.setdefault(rid, now)

    def _fail_orphaned_receiver(self, info: RecvReqInfo) -> None:
        """Report a context-first REQUEST_DATA that no TxSession claimed.

        This resolves the receiver's task, so its RxSession fails through the
        normal transfer-failure path. The sweep runs on the executor thread, not
        the listener's, so the message goes through a worker queue.
        """
        logger.warning(
            f"KV transfer request rid={info.unique_rid} from receiver "
            f"{info.instance_name} rank {info.instance_rank} has no TxSession on this "
            f"rank after {self._publication_ttl_s:.0f}s; failing it"
        )
        self._send_failed_result_to_receiver(info, defer_to_worker=True)

    def _no_submission_msg(
        self, unique_rid: int, slice_id: int, token: bytes, terminal: bool = True
    ) -> list[bytes]:
        return _make_kv_result_msg(
            self._instance_rank,
            unique_rid,
            slice_id,
            terminal,
            AgentResult.NOT_SUBMITTED,
            kv_result_report_token=token,
        )

    def _send_aux_failed(self, write_meta: WriteMeta) -> None:
        message = _make_aux_result_msg(
            self._instance_rank,
            write_meta.unique_rid,
            AgentResult.FAILED,
            kv_result_report_token=write_meta.kv_result_report_token,
        )
        if getattr(write_meta, "requires_destination_drain", False):
            self._remember_write_result(write_meta, message)
        self._get_result_dealer(write_meta.peer_endpoint).send(message)

    def _send_peer_no_submission(self, write_meta: WriteMeta, aux_failure: Optional[bool]) -> None:
        if aux_failure is None:
            return
        # The peer is already marked settled. A sleep fence can interrupt either send.
        message = self._no_submission_msg(
            write_meta.unique_rid, write_meta.receiver_slice_id, write_meta.kv_result_report_token
        )
        self._remember_write_result(write_meta, message)
        if aux_failure:
            self._send_aux_failed(write_meta)
        self._get_result_dealer(write_meta.peer_endpoint).send(message)

    def _remember_write_result(self, meta: WriteMeta, message: list[bytes]) -> None:
        self._save_bounce_result(
            meta.unique_rid, meta.peer_rank, meta.kv_result_report_token, meta.sleep_aware, message
        )

    def _settle_peer_after_aux(self, session: "TxSession", peer_rank: int) -> None:
        """Settle a peer whose in-flight auxiliary write deferred its KV settlement."""
        with session.lock:
            if not (session._routed_cancelled or session.has_failed()):
                return
            if session._settle_unsubmitted_peer_locked(peer_rank) is None:
                return
        info = (self._get_req_info(session.disagg_request_id) or {}).get(
            peer_rank
        ) or session._retired_publications.get(peer_rank)
        if info is not None and getattr(info, "wants_no_submission_result", False):
            self._send_no_submission(info)

    def _release_held_aux(self, session: "TxSession", peer_rank: int) -> None:
        """Release a drained auxiliary write's hold on its peer's KV settlement."""
        with session.lock:
            session._aux_held_peer_ranks.discard(peer_rank)
        self._settle_peer_after_aux(session, peer_rank)

    def _report_unsubmitted_kv(self, session: Optional["TxSession"], write_meta: WriteMeta) -> None:
        """Settle a bounce destination that this piece never wrote, once per peer."""
        if isinstance(session, TxSession):
            self._send_peer_no_submission(
                write_meta, session._settle_unsubmitted_peer(write_meta.peer_rank)
            )
        elif session is None:
            # A retired session settled its idle peers; repeating is harmless.
            self._send_peer_no_submission(write_meta, False)

    def _remember_bounce_settlement(self, info: RecvReqInfo) -> None:
        self._save_bounce_result(
            info.unique_rid,
            info.instance_rank,
            info.kv_result_report_token,
            info.sleep_aware,
            self._no_submission_msg(
                info.unique_rid, info.slice_id or 0, info.kv_result_report_token
            ),
        )

    def _save_bounce_result(
        self, rid: int, peer_rank: int, token: bytes, sleep_aware: bool, message: list[bytes]
    ) -> None:
        """Keep the publication's terminal result replayable if delivery is interrupted."""
        # Legacy cancels carry only the request ID and rank.
        key = (rid, peer_rank, token if sleep_aware else None, message[0])
        with self._sessions_lock:
            self._expired_bounce_requests.pop(key, None)
            self._expired_bounce_requests[key] = (time.monotonic(), message)

    def _send_no_submission(self, info: RecvReqInfo, *, terminal: bool = True) -> None:
        if info.wants_no_submission_result:
            self._remember_bounce_settlement(info)
        message = self._no_submission_msg(
            info.unique_rid, info.slice_id or 0, info.kv_result_report_token, terminal
        )
        try:
            endpoint = self._get_result_receiver_endpoint(info)
        except (KeyError, RuntimeError, ValueError) as error:
            logger.warning(f"Unable to route no-submission evidence for {info.unique_rid}: {error}")
            return
        self._route_result_messages_to_receiver(info, endpoint, [message], defer_to_worker=True)

    def setup_session(self, tx_session: "TxSession"):
        unique_rid = tx_session.disagg_request_id
        owned = tx_session._enforce_physical_ownership
        pre_cancel = False
        cancelled_by_peer = False
        with self._sessions_lock:
            if self._sleep_fenced:
                raise RuntimeError("KV send admission is closed for sleep")
            if self._shutdown_requested:
                raise RuntimeError("cannot create a TxSession after Sender shutdown")
            if owned and unique_rid in self._sessions:
                raise RuntimeError("cannot replace an owned TxSession")
            if unique_rid in self._pre_cancelled_rids:
                pre_cancel = True
                cancelled_by_peer = self._pre_cancelled_rids[unique_rid]
            if not pre_cancel:
                self._retired_rids.pop(unique_rid, None)
                self._sessions[unique_rid] = tx_session if owned else weakref.ref(tx_session)
        if pre_cancel:
            if owned:
                tx_session.cancel_local(by_peer=cancelled_by_peer, report_unsubmitted_aux=False)
                # Make the cancelled session visible only after its terminal
                # state and the previously saved requests are captured. Late
                # creation cannot reopen admission while the listener
                # acknowledges the generation-first cancellation.
                with self._sessions_lock:
                    if self._sleep_fenced:
                        raise RuntimeError("KV send admission is closed for sleep")
                    if self._shutdown_requested:
                        raise RuntimeError("cannot create a TxSession after Sender shutdown")
                    if unique_rid in self._sessions:
                        raise RuntimeError("cannot replace an owned TxSession")
                    # Keep the fence for this immutable request ID after
                    # session cleanup, so delayed creation cannot reopen it.
                    self._routed_cancels.pop(unique_rid, None)
                    with self._peer_requests_lock:
                        req_infos = list(self._peer_requests.get(unique_rid, {}).values())
                    self._sessions[unique_rid] = tx_session
                for info in req_infos:
                    self._queue_session_quiescence(
                        unique_rid, info.instance_name, info.instance_rank
                    )
            else:
                with self._sessions_lock:
                    routed = unique_rid in getattr(self, "_routed_cancels", ())
                if routed:
                    tx_session.cancel_local(
                        by_peer=cancelled_by_peer, report_unsubmitted_aux=False, routed=True
                    )
                else:
                    tx_session.cancel(by_peer=cancelled_by_peer)
                with self._sessions_lock:
                    if self._sleep_fenced:
                        raise RuntimeError("KV send admission is closed for sleep")
                    if self._shutdown_requested:
                        raise RuntimeError("cannot create a TxSession after Sender shutdown")
                    self._sessions[unique_rid] = weakref.ref(tx_session)
                    if unique_rid not in getattr(self, "_routed_cancels", ()):
                        self._pre_cancelled_rids.pop(unique_rid, None)
            return

        req_info = self._get_first_req_info(unique_rid)

        if req_info:
            peer_ri = self._registrar.get_peer_rank_info(
                req_info.instance_name, req_info.instance_rank
            )
            expected_count = len(self._registrar.get_peer_overlap(peer_ri, peer_ri.dp_rank).ranks)
            if self._is_req_ready(unique_rid, expected_count):
                with tx_session.lock:
                    # The executor reads both without the lock, so publish the
                    # time first: a ready session always carries its time.
                    tx_session.peer_ready_time = time.monotonic()
                    tx_session.receiver_ready = True
        return

    def _get_session(self, unique_rid: Optional[int]) -> Optional["TxSession"]:
        session_entry = self._sessions.get(unique_rid)
        if session_entry is None:
            return None
        if isinstance(session_entry, weakref.ReferenceType):
            session = session_entry()
            if session is None:
                logger.warning(f"TxSession {unique_rid} has been garbage collected")
            return session
        return session_entry

    def _begin_task_operation(self, task: SendTaskBase, peer_rank: int) -> Optional[bool]:
        """Return True for admission, None for a duplicate, or False for rejection."""
        if not task.begin_physical_operation(peer_rank):
            return None
        with self._ownership_poison_lock:
            if self._ownership_poisoned is not None:
                task.retire_unsubmitted_physical_operation(peer_rank)
                return False
        with self._sessions_lock:
            session = self._get_session(task._unique_rid)
        if session is None:
            task.retire_unsubmitted_physical_operation(peer_rank)
            return False
        with session.lock:
            if session._closed or session.has_failed() or task.is_done:
                task.retire_unsubmitted_physical_operation(peer_rank)
                return False
            if task.status == TaskStatus.INIT:
                task.status = TaskStatus.TRANSFERRING
            return True

    def _emit_kv_transfer_event(
        self,
        event: str,
        write_meta: WriteMeta,
        *,
        worker_queue_index: Optional[int] = None,
        include_transfer_entries: bool = False,
        outcome: Optional[str] = None,
    ) -> None:
        """Emit descriptor-local evidence without affecting transfer execution."""
        with disagg_diagnostics.suppress_diagnostic_errors():
            if write_meta.meta_type != WriteMetaType.KV or write_meta.src_ptrs.size == 0:
                return
            fields: dict[str, disagg_diagnostics.DiagnosticValue] = {}
            if worker_queue_index is not None:
                fields.update(
                    is_last_slice=write_meta.is_last_slice, worker_queue_index=worker_queue_index
                )
            if include_transfer_entries:
                fields["transfer_entries"] = int(write_meta.sizes.size)
            if outcome is not None:
                fields["outcome"] = outcome
            disagg_diagnostics.emit_event(
                event,
                side="ctx",
                request_id=write_meta.unique_rid,
                request_id_scope=disagg_diagnostics.get_request_id_scope(write_meta.task._params),
                rank_info=self._registrar.self_rank_info,
                slice_id=write_meta.slice_id,
                peer_rank=write_meta.peer_rank,
                receiver_slice_id=write_meta.receiver_slice_id,
                transfer_bytes=write_meta.transfer_bytes,
                **fields,
            )

    def _enqueue(self, write_meta: WriteMeta):
        session = self._get_session(write_meta.unique_rid)
        if session is not None:
            write_meta.agent_generation = getattr(session, "_agent_generation", 0)
        thread_idx = hash((write_meta.unique_rid, write_meta.peer_rank)) % self._num_threads
        if disagg_diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
            self._emit_kv_transfer_event(
                "ctx_transfer_queued", write_meta, worker_queue_index=thread_idx
            )
        # Route by (unique_rid, peer_rank) so that:
        # - Same peer's slices stay ordered on one thread (is_last_slice correctness)
        # - Different peers can run on different threads (better load balancing)
        self._send_task_queues[thread_idx].put(write_meta)

    def _get_or_connect_thread_dealer(self, endpoint: Optional[str]) -> ZMQMessenger:
        """Get or create a per-thread DEALER socket via threading.local().
        Each worker thread gets its own cache so there is no cross-thread
        access to the same ZMQ socket."""
        if endpoint is None:
            raise ValueError("Sender: peer endpoint is None; peer may not have registered yet")
        dealers = getattr(self._thread_local, "dealers", None)
        if dealers is None:
            dealers = {}
            self._thread_local.dealers = dealers
        dealer = dealers.get(endpoint)
        if dealer is None:
            dealer = dealers[endpoint] = _ResultDealer(endpoint, self._can_retry_result)
        return dealer

    def _can_retry_result(self) -> bool:
        return not self._sleep_fenced and not self._shutdown_requested

    def _get_result_dealer(
        self, endpoint: Optional[str], *, legacy_shared: bool = False, owned: bool | None = None
    ) -> ZMQMessenger:
        """Keep legacy early-failure routing outside the ownership bridge."""
        if legacy_shared and not (self._enforce_physical_ownership if owned is None else owned):
            return self._get_or_connect_dealer(endpoint)
        return self._get_or_connect_thread_dealer(endpoint)

    def _report_early_kv_failure(self, meta: WriteMeta, owned: bool) -> None:
        # This worker may retry on the shared dealer. Its control callers must never wait.
        dealer = self._get_result_dealer(meta.peer_endpoint, legacy_shared=True, owned=owned)
        dealer.send_interruptible(
            _make_kv_result_msg(
                self._instance_rank,
                meta.unique_rid,
                meta.receiver_slice_id,
                True,
                AgentResult.FAILED,
                kv_result_report_token=meta.kv_result_report_token,
            ),
            should_retry=self._can_retry_result,
        )

    def _load_deferred_peer_locked(self, name: str) -> None:
        pending = self._deferred_remote_agents.get(name)
        if pending is None or self._agent_failed or self._shutdown_requested or self._sleep_fenced:
            return
        descriptor, retry_at = pending
        now = time.monotonic()
        disconnects = getattr(self, "_peer_disconnect_failures", {})
        if disconnects.get(name, 0) > 0:
            instance = self._peer_instance_key(name)
            if instance in getattr(self, "_instance_probing", ()):
                return
            if now < getattr(self, "_instance_probe_hold_until", {}).get(instance, 0.0):
                return
        if self._peer_transfer_counts.get(name) or now < retry_at:
            return
        try:
            if name in self._loaded_remote_agents:
                self._agent.invalidate_remote_agent(name)
                self._loaded_remote_agents.discard(name)
            self._agent.load_remote_agent(name, descriptor)
        except RuntimeError as error:
            disconnected = disconnects.get(name, 0) > 0
            heard = disconnected and self._peer_heard_since_last_failure_locked(name)
            if disconnected:
                self.__dict__.setdefault("_peer_disconnect_heard_seq", {})[name] = getattr(
                    self, "_peer_heard_seq", {}
                ).get(name, 0)
            if disconnected and not heard:
                logger.warning(f"Reloading NIXL peer {name} after a disconnect failed: {error}")
                self._defer_disconnected_peer_locked(name, descriptor)
                return
            self._deferred_remote_agents[name] = (descriptor, time.monotonic() + 1.0)
            failures = self.__dict__.setdefault("_peer_load_failures", {})
            failures[name] = failures.get(name, 0) + 1
            rebuilt_for = self.__dict__.setdefault("_peer_rebuild_descriptors", {})
            recover = getattr(self, "_recover_agent", None)
            if (
                recover is None
                or failures[name] < _PEER_LOAD_ATTEMPTS_BEFORE_RECOVERY
                or rebuilt_for.get(name) == descriptor
                # A rebuild waits for every receive to retire while all sends stay
                # fenced; keep this failure peer-local until it can run promptly.
                or not self._fence_agent_unless_receiving()
            ):
                if failures[name] == 1:
                    logger.warning(f"Loading NIXL metadata for peer {name} failed: {error}")
                return
            # A failed load can leave backend connection state under this peer
            # name that makes every later load on this agent fail. A rebuilt
            # agent starts without it and replays the retained descriptor. If
            # that descriptor fails on the rebuilt agent too, only this peer
            # stays unavailable until it registers a different descriptor.
            logger.error(
                f"Loading NIXL metadata for peer {name} failed {failures[name]} times; "
                f"rebuilding the local agent: {error}"
            )
            rebuilt_for[name] = descriptor
            failures.clear()
            recover(self._agent_generation)
            return
        getattr(self, "_peer_load_failures", {}).pop(name, None)
        getattr(self, "_peer_rebuild_descriptors", {}).pop(name, None)
        self._remote_agent_descriptors[name] = descriptor
        self._loaded_remote_agents.add(name)
        del self._deferred_remote_agents[name]

    def _fence_agent_unless_receiving(self) -> bool:
        """Close send and receive admission unless a receive may hold published destinations."""

        def fence() -> None:
            with self._admission_lock:
                self._agent_failed = True

        fence_unless_receiving = getattr(self, "_fence_unless_receiving", None)
        if fence_unless_receiving is None:
            fence()
            return True
        return fence_unless_receiving(fence)

    @staticmethod
    def _is_remote_disconnect_detail(detail: Optional[str]) -> bool:
        return detail is not None and _NIXL_REMOTE_DISCONNECT_STATUS in detail

    def _note_peer_heard(self, name: str) -> None:
        heard = self.__dict__.setdefault("_peer_heard_seq", {})
        heard[name] = heard.get(name, 0) + 1

    def _peer_heard_since_last_failure_locked(self, name: str) -> bool:
        heard_seq = getattr(self, "_peer_heard_seq", {}).get(name, 0)
        last_failure_seq = getattr(self, "_peer_disconnect_heard_seq", {}).get(name, 0)
        return heard_seq > last_failure_seq

    def _peer_instance_key(self, name: str) -> str:
        return getattr(self, "_peer_instance_names", {}).get(name, name)

    def _clear_peer_disconnect_failures_locked(
        self,
        names: set[str],
        succeeded_generation: int,
        *,
        probed_names: Optional[set[str] | frozenset[str]] = None,
    ) -> None:
        if succeeded_generation != self._agent_generation or self._agent_failed:
            return
        failures = getattr(self, "_peer_disconnect_failures", None)
        heard_seq = getattr(self, "_peer_disconnect_heard_seq", None)
        instance_failures = getattr(self, "_instance_disconnect_failures", None)
        instance_holds = getattr(self, "_instance_probe_hold_until", None)
        for name in names:
            if name in self._deferred_remote_agents:
                continue
            if failures is not None:
                failures.pop(name, None)
            if heard_seq is not None:
                heard_seq.pop(name, None)
            if probed_names is not None and name in probed_names:
                instance = self._peer_instance_key(name)
                if instance_failures is not None:
                    instance_failures.pop(instance, None)
                if instance_holds is not None:
                    instance_holds.pop(instance, None)

    def _forget_peer_disconnect_locked(self, name: str) -> None:
        failures = getattr(self, "_peer_disconnect_failures", None)
        if failures is not None:
            failures.pop(name, None)
        heard = getattr(self, "_peer_disconnect_heard_seq", None)
        if heard is not None:
            heard.pop(name, None)
        pending = self._deferred_remote_agents.get(name)
        if pending is not None:
            self._deferred_remote_agents[name] = (pending[0], 0.0)
        instance = self._peer_instance_key(name)
        instance_failures = getattr(self, "_instance_disconnect_failures", None)
        if instance_failures is not None:
            instance_failures.pop(instance, None)
        instance_holds = getattr(self, "_instance_probe_hold_until", None)
        if instance_holds is not None:
            instance_holds.pop(instance, None)

    def _defer_disconnected_peer_locked(
        self, name: str, descriptor: bytes, *, wait_s: float = 0.0
    ) -> None:
        now = time.monotonic()
        failures = self.__dict__.setdefault("_peer_disconnect_failures", {})
        attempt = failures.get(name, 0) + 1
        failures[name] = attempt
        heard_seq = getattr(self, "_peer_heard_seq", {}).get(name, 0)
        self.__dict__.setdefault("_peer_disconnect_heard_seq", {})[name] = heard_seq
        backoff_s = min(
            _PEER_DISCONNECT_BACKOFF_INITIAL_S * (1 << min(attempt - 1, 16)),
            _PEER_DISCONNECT_BACKOFF_MAX_S,
        )
        instance = self._peer_instance_key(name)
        instance_failures = self.__dict__.setdefault("_instance_disconnect_failures", {})
        instance_attempt = instance_failures.get(instance, 0) + 1
        instance_failures[instance] = instance_attempt
        hold_s = (
            _PEER_DISCONNECT_PROBE_HOLD_MULTIPLIER * wait_s
            if instance_attempt >= 2 and wait_s > 0.0
            else 0.0
        )
        if hold_s > 0.0:
            holds = self.__dict__.setdefault("_instance_probe_hold_until", {})
            holds[instance] = max(holds.get(instance, 0.0), now + hold_s)
        if attempt == 1:
            logger.warning(
                f"NIXL peer {name} disconnected; scheduling peer metadata refresh in "
                f"{max(backoff_s, hold_s):.1f}s"
            )
        self._deferred_remote_agents[name] = (descriptor, now + backoff_s)

    def _handle_peer_disconnect_locked(
        self, name: str, failed_generation: int, *, wait_s: float = 0.0
    ) -> None:
        if (
            failed_generation != self._agent_generation
            or self._agent_failed
            or self._shutdown_requested
            or name in self._deferred_remote_agents
        ):
            return
        descriptor = self._remote_agent_descriptors.get(name)
        if descriptor is None:
            return
        self._defer_disconnected_peer_locked(name, descriptor, wait_s=wait_s)

    @contextmanager
    def _peer_transfers(
        self,
        requests: tuple[TransferRequest, ...],
        *,
        on_release: Optional[Callable[[], None]] = None,
        kv_binding_version: int = 0,
    ) -> Iterator[frozenset[str]]:
        """Track per-peer active transfers; ``on_release`` runs under ``_loaded_remote_agents_lock``
        after counts and probe leases are released and before drained peers reload."""
        names = {request.remote_name for request in requests}
        probed: set[str] = set()
        probed_instances: set[str] = set()
        with self._loaded_remote_agents_lock:
            probing = self.__dict__.setdefault("_peer_probing", set())
            instance_probing = self.__dict__.setdefault("_instance_probing", set())
            disconnect_failures = getattr(self, "_peer_disconnect_failures", {})
            instance_holds = getattr(self, "_instance_probe_hold_until", {})
            now = time.monotonic()
            for name in names:
                # A queued publication can outlive a refresh. Check again while acquiring the lease.
                if not self._peer_kv_bindings.matches_publication(name, kv_binding_version):
                    raise _TransferNotSubmittedError(f"KV binding changed for peer {name}")
                instance = self._peer_instance_key(name)
                if name in probing or (
                    disconnect_failures.get(name, 0) > 0 and instance in instance_probing
                ):
                    raise _TransferNotSubmittedError(
                        f"NIXL peer {name} is probing after disconnect"
                    )
                if disconnect_failures.get(name, 0) > 0 and now < instance_holds.get(instance, 0.0):
                    raise _TransferNotSubmittedError(
                        f"NIXL peer {name} is awaiting disconnect probe backoff"
                    )
                self._load_deferred_peer_locked(name)
                if name in self._deferred_remote_agents:
                    raise _TransferNotSubmittedError(
                        f"NIXL peer {name} is awaiting metadata refresh"
                    )
            for name in names:
                if disconnect_failures.get(name, 0) > 0:
                    instance = self._peer_instance_key(name)
                    if self._peer_transfer_counts.get(name, 0) > 0 or instance in probed_instances:
                        raise _TransferNotSubmittedError(
                            f"NIXL peer {name} is probing after disconnect"
                        )
                    probed.add(name)
                    probed_instances.add(instance)
            for name in probed:
                probing.add(name)
            for instance in probed_instances:
                instance_probing.add(instance)
            for name in names:
                self._peer_transfer_counts[name] = self._peer_transfer_counts.get(name, 0) + 1
        try:
            yield frozenset(probed)
        finally:
            with self._loaded_remote_agents_lock:
                drained: list[str] = []
                for name in names:
                    self._peer_transfer_counts[name] -= 1
                    if self._peer_transfer_counts[name] == 0:
                        del self._peer_transfer_counts[name]
                        drained.append(name)
                probing = getattr(self, "_peer_probing", None)
                if probing is not None:
                    probing.difference_update(probed)
                instance_probing = getattr(self, "_instance_probing", None)
                if instance_probing is not None:
                    instance_probing.difference_update(probed_instances)
                if on_release is not None:
                    on_release()
                for name in drained:
                    self._load_deferred_peer_locked(name)

    def _submit_direct_transfer(
        self,
        task: SendTaskBase,
        peer_rank: int,
        requests: tuple[TransferRequest, ...],
        on_submitted: Optional[Callable[[], None]],
        agent_generation: Optional[int],
        kv_binding_version: int,
        session: Optional["TxSession"] = None,
    ) -> tuple[bool, Optional[str]]:
        recover = self._recover_agent
        assert recover is not None
        retirement_event = None
        disconnected_peer: Optional[str] = None
        disconnected_wait_s = 0.0
        timed_out_probe_peer: Optional[str] = None
        timed_out_probe_wait_s = 0.0
        fenced_probe_outcome: Optional[list[bool]] = None
        succeeded_peers: set[str] = set()
        peer_state_generation: Optional[int] = None
        probed_peers: set[str] = set()

        def finalize_peer_state() -> None:
            if peer_state_generation is not None:
                failed = {
                    peer for peer in (disconnected_peer, timed_out_probe_peer) if peer is not None
                }
                cleared = succeeded_peers - failed if failed else succeeded_peers
                if cleared:
                    self._clear_peer_disconnect_failures_locked(
                        cleared, peer_state_generation, probed_names=probed_peers
                    )
                if disconnected_peer is not None:
                    self._handle_peer_disconnect_locked(
                        disconnected_peer, peer_state_generation, wait_s=disconnected_wait_s
                    )
            if (
                timed_out_probe_peer is not None
                and not self._shutdown_requested
                and not (fenced_probe_outcome is not None and fenced_probe_outcome[0])
            ):
                if (
                    timed_out_probe_peer not in self._deferred_remote_agents
                    and (descriptor := self._remote_agent_descriptors.get(timed_out_probe_peer))
                    is not None
                ):
                    self._defer_disconnected_peer_locked(
                        timed_out_probe_peer, descriptor, wait_s=timed_out_probe_wait_s
                    )

        with (
            self._peer_transfers(
                requests, on_release=finalize_peer_state, kv_binding_version=kv_binding_version
            ) as active_probes,
            self._agent_operation_gate.transfer(),
        ):
            probed_peers.update(active_probes)
            generation = self._agent_generation
            if agent_generation is not None and agent_generation != generation:
                return False, "transfer belongs to a retired NIXL agent generation"
            completed, detail = False, "NIXL agent recovery is pending"
            if not self._agent_failed:
                try:
                    for member in requests:
                        if member.op == TransferOp.WRITE and not self._agent.check_remote_descs(
                            member.remote_name, member.dst_descs
                        ):
                            raise RuntimeError("NIXL WRITE remote descriptors unavailable")
                except Exception as error:
                    raise _TransferNotSubmittedError(
                        "NIXL sender rejected transfer before backend submission"
                    ) from error
                # Reserve the whole operation: a sibling can fail this task
                # between group members, while the next member can still submit.
                with session.lock if session is not None else nullcontext():
                    if session is not None and (
                        session._closed
                        or session.has_failed()
                        or session.status == SessionStatus.TRANSFERRED
                    ):
                        raise _TransferNotSubmittedError(
                            "NIXL transfer session is closed or terminal"
                        )
                    with self._admission_lock:
                        if self._agent_failed:
                            return False, "NIXL agent recovery is pending"
                        if self._shutdown_requested:
                            raise _TransferNotSubmittedError("NIXL transfer admission is closed")
                        if session is not None:
                            if getattr(session, "_agent_generation", None) is None:
                                session._agent_generation = generation
                            elif session._agent_generation != generation:
                                raise _TransferNotSubmittedError(
                                    "NIXL session belongs to a retired agent"
                                )
                        _admit_kv_write_locked(session, task, peer_rank)
                        with task.lock:
                            task._native_inflight += 1
                try:
                    completed, detail = True, None
                    for index, member in enumerate(requests):
                        with self._admission_lock:
                            if self._agent_failed:
                                completed, detail = False, "NIXL agent recovery is pending"
                                break
                        status = None
                        retired = True
                        fenced_during_wait = False
                        wait_s = 0.0
                        submit_started_at = time.monotonic()
                        try:
                            # Direct recovery runs only with the native agent, whose wait is interruptible.
                            agent = cast("BindingsNixlTransferAgent", self._agent)
                            status = agent.submit_transfer_requests(member)
                            if index == 0 and on_submitted is not None:
                                with disagg_diagnostics.suppress_diagnostic_errors():
                                    on_submitted()
                            completed = status.wait(
                                timeout_ms=max(1, int(self._retirement_timeout_s * 1000)),
                                stop_requested=lambda: self._agent_failed,
                            )
                            wait_s = max(0.0, time.monotonic() - submit_started_at)
                            poll_slice_s = min(0.1, self._retirement_timeout_s / 2.0)
                            fenced_during_wait = (
                                self._agent_failed
                                and wait_s < self._retirement_timeout_s - poll_slice_s
                            )
                            if not completed:
                                detail = status.last_status_str()
                        except RuntimeError as error:
                            wait_s = max(0.0, time.monotonic() - submit_started_at)
                            completed, detail = False, str(error)
                        finally:
                            if status is not None:
                                if getattr(status, "in_progress", False) is True:
                                    retired = False
                                else:
                                    try:
                                        retired = status.release()
                                    except RuntimeError:
                                        retired = False
                            if not retired:
                                if (
                                    status is not None
                                    and fenced_during_wait
                                    and member.remote_name in probed_peers
                                ):
                                    fenced_probe_outcome = [False]
                                    self.__dict__.setdefault("_fenced_probe_statuses", {})[
                                        id(status)
                                    ] = (member.remote_name, fenced_probe_outcome)
                                retirement_event = threading.Event()
                                self._unreleased_statuses.append(
                                    (status, task, peer_rank, retirement_event)
                                )
                                with self._admission_lock:
                                    self._agent_failed = True
                                completed, detail = False, "NIXL request awaits agent teardown"
                            del status
                        if not completed:
                            if retired and self._is_remote_disconnect_detail(detail):
                                disconnected_peer = member.remote_name
                                disconnected_wait_s = wait_s
                                peer_state_generation = generation
                            elif not retired and member.remote_name in probed_peers:
                                timed_out_probe_peer = member.remote_name
                                timed_out_probe_wait_s = wait_s
                            break
                        succeeded_peers.add(member.remote_name)
                        peer_state_generation = generation
                finally:
                    if retirement_event is None:
                        with task.lock:
                            task._native_inflight -= 1
        if self._agent_failed:
            recover(generation)
        started_at = time.monotonic()
        if retirement_event is not None and not retirement_event.wait(self._retirement_timeout_s):
            # Keep the handle and its memory rooted. Ordinary error cleanup
            # cannot safely recycle these buffers after retirement times out.
            self._fail_agent_recovery(generation, getattr(task, "_unique_rid", -1), started_at)
            raise SystemExit("NIXL agent retirement timed out")
        return completed, detail

    def _fail_agent_recovery(self, generation: int, request_id: int, started_at: float) -> None:
        """Retain native roots and report fatal expiry through the captured executor handler."""
        callback = self._recovery_fatal_callback
        assert callback is not None
        agent = cast("BindingsNixlTransferAgent", self._agent)
        callback(
            QuiescenceFatalEvent(
                request_id=request_id,
                direction="send",
                reason=f"NIXL agent {agent.name}, generation={generation}: recovery timed out",
                started_at=started_at,
                deadline=started_at + self._retirement_timeout_s,
                expired_at=time.monotonic(),
            )
        )

    def _submit_transfer(
        self,
        task: SendTaskBase,
        peer_rank: int,
        request: TransferRequest | _TransferRequestGroup | fabric_writer.FabricJob,
        on_submitted: Optional[Callable[[], None]] = None,
        *,
        agent_generation: Optional[int] = None,
        kv_binding_version: int = 0,
        session: Optional["TxSession"] = None,
    ) -> tuple[bool, Optional[str]]:
        if isinstance(request, fabric_writer.FabricJob):
            # A failed fabric write re-enters this path with its transfer-agent request, so the
            # retry takes the same admission, agent generation check, recovery fencing and bounce
            # drain settlement as any write.
            request.resubmit = lambda fallback: self._submit_transfer(
                task,
                peer_rank,
                fallback,
                agent_generation=agent_generation,
                kv_binding_version=kv_binding_version,
                session=session,
            )
            return self._submit_fabric_job(task, peer_rank, request, on_submitted, session)
        requests = request.requests if isinstance(request, _TransferRequestGroup) else (request,)
        owned = self._owns_task(task)
        if not owned and getattr(self, "_recover_agent", None) is not None:
            return self._submit_direct_transfer(
                task,
                peer_rank,
                requests,
                on_submitted,
                agent_generation,
                kv_binding_version,
                session,
            )
        peer_lease = (
            self._peer_transfers(requests, kv_binding_version=kv_binding_version)
            if not owned and getattr(self, "_peer_refresh_enabled", False)
            else nullcontext()
        )
        with peer_lease:
            return self._submit_fallback_transfer(
                task, peer_rank, request, requests, on_submitted, session, owned
            )

    def _submit_fallback_transfer(
        self,
        task: SendTaskBase,
        peer_rank: int,
        request: TransferRequest | _TransferRequestGroup,
        requests: tuple[TransferRequest, ...],
        on_submitted: Optional[Callable[[], None]],
        session: Optional["TxSession"],
        owned: bool,
    ) -> tuple[bool, Optional[str]]:
        try:
            # This query cannot submit a transfer. Reject before acquiring backend ownership.
            for member in requests:
                if member.op == TransferOp.WRITE and not self._agent.check_remote_descs(
                    member.remote_name, member.dst_descs
                ):
                    raise RuntimeError("NIXL WRITE remote descriptors unavailable")
        except Exception as error:
            if owned:
                task.retire_unsubmitted_physical_operation(peer_rank)
            raise _TransferNotSubmittedError(
                "NIXL sender rejected transfer before backend submission"
            ) from error
        if not owned:
            _reserve_native_write(session, task, peer_rank)
            try:
                for index, member in enumerate(requests):
                    try:
                        status = self._agent.submit_transfer_requests(member)
                    except RuntimeError as error:
                        # The native bounce-capable agent raises only before it
                        # posts a request. Earlier members of a group were posted.
                        if index > 0 or getattr(self._agent, "bounce_enabled", False) is not True:
                            raise
                        with session.lock if session is not None else nullcontext():
                            _withdraw_kv_write_locked(session, task, peer_rank)
                        raise _TransferNotSubmittedError(
                            "NIXL could not create the transfer request"
                        ) from error
                    if index == 0 and on_submitted is not None:
                        with disagg_diagnostics.suppress_diagnostic_errors():
                            on_submitted()
                    if not status.wait():
                        detail = getattr(status, "last_status_str", lambda: None)()
                        # The drain ACK may take a transfer timeout; the caller retains
                        # the status for _poll_in_doubt_transfers instead of blocking here.
                        if (
                            member.op == TransferOp.WRITE
                            and getattr(self._agent, "bounce_enabled", False) is True
                        ):
                            bounce_status = cast("BindingsNixlTransferStatus", status)
                            if not bounce_status.wait_for_bounce_scatter_drain(0):
                                raise _DestinationDrainUnproven(detail, bounce_status)
                        if getattr(status, "in_progress", False) is True:
                            raise _DestinationDrainUnproven(
                                detail, cast("BindingsNixlTransferStatus", status)
                            )
                        return False, detail
                return True, None
            finally:
                with task.lock:
                    task._native_inflight -= 1

        group_status = (
            _TransferGroupStatus() if isinstance(request, _TransferRequestGroup) else None
        )

        def submit() -> TransferStatus | _TransferGroupStatus:
            if group_status is None:
                return self._agent.submit_transfer_requests(request)
            for member in requests:
                group_status.statuses.append(self._agent.submit_transfer_requests(member))
            group_status.submission_complete = True
            return group_status

        with self._ownership_poison_lock:
            if self._ownership_poisoned is not None:
                error = self._ownership_poisoned
                task.retire_unsubmitted_physical_operation(peer_rank)
                raise _TransferNotSubmittedError(
                    "NIXL sender rejected transfer before backend submission"
                ) from error
            task.begin_backend_submission(peer_rank, request)
        try:
            # SUBMITTING already retains the request. Neither backend admission
            # nor completion may hold the lock needed by deadline containment.
            if group_status is not None:
                # Keep earlier handles if a later submission raises. Until all
                # submissions finish, the group cannot attest quiescence.
                task.record_backend_submission(peer_rank, group_status)
            status = submit()
            if group_status is None:
                task.record_backend_submission(peer_rank, status)
        except Exception as error:
            with self._ownership_poison_lock:
                self._ownership_poisoned = error
                task.mark_physical_operation_in_doubt(peer_rank)
            return False, str(error)
        if on_submitted is not None:
            with disagg_diagnostics.suppress_diagnostic_errors():
                on_submitted()
        try:
            if not status.wait():
                # A non-success query is a logical transfer failure, but the
                # current binding does not expose a backend-defined proof that
                # the request handle has released every memory accessor. Treat
                # it as physically unresolved until that contract is available.
                detail = getattr(status, "last_status_str", lambda: "<no detail>")()
                error = RuntimeError(f"NIXL transfer outcome is ambiguous: {detail}")
                with self._ownership_poison_lock:
                    self._ownership_poisoned = error
                    task.mark_physical_operation_in_doubt(peer_rank)
                return False, detail
        except Exception as error:
            with self._ownership_poison_lock:
                self._ownership_poisoned = error
                task.mark_physical_operation_in_doubt(peer_rank)
            return False, str(error)
        if not task.retire_backend_done_physical_operation(peer_rank):
            return False, "quiescence deadline expired before backend completion"
        return True, None

    def _submit_fabric_job(
        self,
        task: SendTaskBase,
        peer_rank: int,
        job: fabric_writer.FabricJob,
        on_submitted: Optional[Callable[[], None]],
        session: Optional["TxSession"],
    ) -> tuple[bool, Optional[str]]:
        """Run a fabric job (built only for tasks without physical ownership) to completion.

        The job takes the same session admission and in-flight reservation as a transfer-agent
        write and holds them until its copies and any retry end, so a cancellation never sees its
        pages as free while a copy may still land in them.
        """
        threads = self._fabric_job_threads
        ident = threading.get_ident()
        # Register before the shutdown check: shutdown sets the flag before it waits for the
        # registered threads, so this job is either refused here or drained by shutdown.
        threads.add(ident)
        try:
            try:
                if self._shutdown_requested:
                    raise _TransferNotSubmittedError("NIXL transfer admission is closed")
                _reserve_native_write(session, task, peer_rank)
            except BaseException:
                self._fabric.discard(job)
                raise
            try:
                status = self._fabric.submit(job)
                if on_submitted is not None:
                    with disagg_diagnostics.suppress_diagnostic_errors():
                        on_submitted()
                try:
                    completed = status.wait()
                except (_DestinationDrainUnproven, _TransferNotSubmittedError):
                    raise
                except Exception as error:
                    if job.fallback_started:
                        # The transfer-agent retry may have posted a write: not a rejection.
                        raise
                    # Only a quiesced job retries through the transfer agent, so no copy is in
                    # flight.
                    raise _TransferNotSubmittedError(
                        "NIXL fabric retry rejected before backend submission"
                    ) from error
                detail = None if completed else status.last_status_str()
                if not completed and status.unquiesced:
                    # Without physical ownership a failed result lets both sides release the
                    # request's pages while a copy may still land in them: stop instead.
                    fabric_writer.fail_stop(
                        f"unquiesced write for request {getattr(task, '_unique_rid', '?')}: {detail}"
                    )
                return completed, detail
            except _TransferNotSubmittedError:
                # No copy and no retry write is in flight, so the peer may be settled.
                with session.lock if session is not None else nullcontext():
                    _withdraw_kv_write_locked(session, task, peer_rank)
                raise
            finally:
                with task.lock:
                    task._native_inflight -= 1
        finally:
            threads.discard(ident)

    def _try_send_refusal(self, endpoint: str, message: list[bytes]) -> bool:
        try:
            return self._get_or_connect_thread_dealer(endpoint).try_send(message)
        except zmq.ZMQError as error:
            logger.warning(f"Cannot send KV refusal to {endpoint}: {error}")
            return False

    def _process_task_queue(self, thread_idx: int):
        device_id = self._device_id
        torch.cuda.set_device(device_id)
        CUASSERT(cudart.cudaSetDevice(device_id))

        task_queue = self._send_task_queues[thread_idx]
        # A sleep fence interrupts ordinary sends. Keep token-specific refusals
        # across the barrier and let other peers make progress while one is full.
        retries: dict[str, OrderedDict[tuple[bytes, ...], float]] = {}
        retry_at = 0.0
        retry_delay = 0.01
        # A blocked peer cannot consume another peer's ACK or result capacity.
        pending_counts: Counter[tuple[str, bool]] = Counter()
        try:
            while True:
                if retries and (now := time.monotonic()) >= retry_at:
                    progressed = False
                    for endpoint, pending in list(retries.items()):
                        for _ in range(min(len(pending), 32)):
                            frames, expiry = next(iter(pending.items()))
                            if not self._try_send_refusal(endpoint, list(frames)):
                                if now < expiry:
                                    break
                                logger.error(
                                    f"KV refusal expired for {endpoint}. Writer proof remains unconfirmed."
                                )
                            pending.popitem(last=False)
                            key = (endpoint, frames[0] == MessageType.SESSION_QUIESCED)
                            pending_counts[key] -= 1
                            if not pending_counts[key]:
                                del pending_counts[key]
                            progressed = True
                        if not pending:
                            del retries[endpoint]
                    retry_delay = 0.01 if progressed else min(retry_delay * 2, 0.25)
                    retry_at = now + retry_delay
                if self._pending_settlements[thread_idx]:
                    self._poll_in_doubt_transfers(thread_idx)
                    if any(
                        pending.initial_report is not None
                        for pending in self._pending_settlements[thread_idx].values()
                    ):
                        # A later queued FAILED may describe only an unsubmitted
                        # chunk. It must never overtake the earlier IN_DOUBT.
                        time.sleep(0.01)
                        continue
                    try:
                        write_meta = task_queue.get(timeout=0.01)
                    except queue.Empty:
                        continue
                elif retries:
                    try:
                        write_meta = task_queue.get(timeout=max(0, retry_at - time.monotonic()))
                    except queue.Empty:
                        continue
                else:
                    write_meta = task_queue.get()
                if write_meta is None:
                    break
                if isinstance(write_meta, threading.Event):
                    write_meta.set()
                    continue
                if isinstance(write_meta, _SessionQuiescence):
                    if not self._send_session_quiesced(write_meta):
                        task_queue.put(write_meta)
                        time.sleep(0.01)
                    continue
                if isinstance(write_meta, tuple):
                    endpoint, message = write_meta
                    if self._enforce_physical_ownership or self._context_first_ownership:
                        try:
                            self._get_or_connect_thread_dealer(endpoint).send(message)
                        except zmq.ZMQError as error:
                            logger.warning(f"Failed to send transfer rejection: {error}")
                    elif endpoint in retries or not self._try_send_refusal(endpoint, message):
                        frames = tuple(message)
                        if endpoint in retries and frames in retries[endpoint]:
                            continue
                        key = (endpoint, frames[0] == MessageType.SESSION_QUIESCED)
                        if pending_counts[key] >= self._MAX_DEFERRED_RESULTS:
                            logger.error(
                                f"KV refusal backlog full for {endpoint}. Writer proof remains unconfirmed."
                            )
                            continue
                        retries.setdefault(endpoint, OrderedDict())[frames] = (
                            time.monotonic() + self._retirement_ttl_s
                        )
                        pending_counts[key] += 1
                    continue
                if disagg_diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
                    self._emit_kv_transfer_event(
                        "ctx_worker_dequeued", write_meta, worker_queue_index=thread_idx
                    )
                try:
                    if write_meta.meta_type == WriteMetaType.AUX:
                        logger.debug(
                            "_process_task_queue[%d]: delivering aux task to agent: %s",
                            thread_idx,
                            write_meta,
                        )
                        self._deliver_aux_to_agent(write_meta)
                    else:
                        self._deliver_kv_to_agent(write_meta)
                except Exception as e:
                    logger.error(
                        f"_process_task_queue[{thread_idx}]: unhandled exception for "
                        f"unique_rid={write_meta.unique_rid}: {e}"
                    )
                    write_meta.task.fail(e)
        finally:
            # Clean up this thread's DEALER sockets. threading.local storage
            # is only accessible from the owning thread, so shutdown must
            # happen here rather than in Sender.shutdown().
            dealers = getattr(self._thread_local, "dealers", None)
            if dealers:
                for endpoint, dealer in dealers.items():
                    try:
                        dealer.stop()
                    except Exception as e:
                        logger.warning(
                            f"_process_task_queue[{thread_idx}]: failed to stop dealer "
                            f"for endpoint {endpoint}: {e}"
                        )
                dealers.clear()

    def _retain_in_doubt_transfer(
        self,
        write_meta: WriteMeta,
        initial_report: Optional[list[bytes]],
        *,
        bounce_status: Optional[BindingsNixlTransferStatus] = None,
        session: Optional["TxSession"] = None,
    ) -> None:
        thread_idx = hash((write_meta.unique_rid, write_meta.peer_rank)) % self._num_threads
        key = (write_meta.task, write_meta.peer_rank)
        if key in self._pending_settlements[thread_idx]:
            return
        pending = _PendingSettlement(
            write_meta, initial_report, bounce_status=bounce_status, session=session
        )
        self._pending_settlements[thread_idx][key] = pending
        if initial_report is None:
            return
        try:
            self._get_result_dealer(write_meta.peer_endpoint).send(initial_report)
        except Exception as error:
            logger.warning(f"Failed to report ambiguous transfer; retaining evidence: {error}")
            pending.report_error_logged = True
        else:
            pending.initial_report = None

    def _poll_in_doubt_transfers(self, thread_idx: int) -> None:
        pending_transfers = self._pending_settlements[thread_idx]
        for key, pending in list(pending_transfers.items()):
            meta = pending.write_meta
            try:
                dealer = self._get_result_dealer(meta.peer_endpoint)
                if pending.initial_report is not None:
                    dealer.send(pending.initial_report)
                    pending.initial_report = None
                if not pending.backend_done:
                    pending.backend_done = (
                        meta.task.poll_in_doubt_physical_operation(meta.peer_rank)
                        if pending.bounce_status is None
                        else pending.bounce_status.wait_for_bounce_scatter_drain(0)
                    )
                    if not pending.backend_done:
                        continue
                if meta.meta_type == WriteMetaType.AUX:
                    # Without ownership, a receiver takes a drained auxiliary
                    # write's FAILED as that writer's terminal report.
                    message = _make_aux_result_msg(
                        self._instance_rank,
                        meta.unique_rid,
                        AgentResult.FAILED
                        if pending.bounce_status is not None
                        else AgentResult.FAILED_QUIESCED,
                        kv_result_report_token=meta.kv_result_report_token,
                    )
                else:
                    message = _make_kv_result_msg(
                        self._instance_rank,
                        meta.unique_rid,
                        meta.receiver_slice_id,
                        True,
                        AgentResult.FAILED_QUIESCED,
                        kv_result_report_token=meta.kv_result_report_token,
                    )
                dealer.send(message)
                if pending.session is not None:
                    self._release_held_aux(pending.session, meta.peer_rank)
            except Exception as error:
                # Sending may have escaped before raising. A duplicate settlement
                # is idempotent; losing the only remaining report is not safe.
                if not pending.report_error_logged:
                    logger.warning(f"Failed to report physical settlement; will retry: {error}")
                    pending.report_error_logged = True
                continue
            with meta.task.lock:
                if meta.meta_type == WriteMetaType.AUX:
                    cast(AuxSendTask, meta.task)._transfer_count += 1
                else:
                    cast(KVSendTask, meta.task).transferred_count += 1
            del pending_transfers[key]

    @staticmethod
    @nvtx_range("_make_agent_request")
    def _make_agent_request(
        write_meta: WriteMeta, device_id: int
    ) -> TransferRequest | _TransferRequestGroup:
        if not (write_meta.src_ptrs.size == write_meta.dst_ptrs.size == write_meta.sizes.size):
            raise ValueError(
                f"Pointer/size mismatch for unique_rid={write_meta.unique_rid}: "
                f"{write_meta.src_ptrs.size=}, "
                f"{write_meta.dst_ptrs.size=}, "
                f"{write_meta.sizes.size=}"
            )
        if write_meta.meta_type == WriteMetaType.AUX:
            groups = (_TransferGroup("DRAM", "DRAM", 0, write_meta.src_ptrs.size),)
        else:
            if write_meta.dst_device_id is None:
                raise RuntimeError(
                    f"_make_agent_request: dst_device_id is None for KV transfer "
                    f"unique_rid={write_meta.unique_rid}"
                )
            groups = write_meta.transfer_groups or (
                _TransferGroup("VRAM", "VRAM", 0, write_meta.src_ptrs.size),
            )

        memory_types = {"VRAM": MemoryType.VRAM, "DRAM": MemoryType.DRAM}
        requests = []
        for group in groups:
            span = slice(group.start, group.stop)
            src_dev = device_id if group.src_memory_type == "VRAM" else 0
            dst_dev = write_meta.dst_device_id if group.dst_memory_type == "VRAM" else 0
            src_memory_descs = MemoryDescs.from_arrays_uniform_device(
                memory_types[group.src_memory_type],
                write_meta.src_ptrs[span],
                write_meta.sizes[span],
                src_dev,
            )
            dst_memory_descs = MemoryDescs.from_arrays_uniform_device(
                memory_types[group.dst_memory_type],
                write_meta.dst_ptrs[span],
                write_meta.sizes[span],
                dst_dev,
            )
            # TransferRequest moves the descriptors; do not access them afterwards.
            requests.append(
                TransferRequest(
                    TransferOp.WRITE, src_memory_descs, dst_memory_descs, write_meta.peer_name, None
                )
            )
        return requests[0] if len(requests) == 1 else _TransferRequestGroup(tuple(requests))

    def _build_kv_request(self, write_meta: WriteMeta, owned: bool):
        """The KV write as a fabric job when eligible, else the transfer-agent request.

        Fabric writes serve only device-to-device writes of tasks without physical ownership
        enforcement; every other write keeps the transfer agent.
        """

        def make_agent_request():
            return Sender._make_agent_request(write_meta, device_id=self._device_id)

        if (
            self._fabric is not None
            and not owned
            and len(write_meta.transfer_groups) <= 1
            and all(
                group.src_memory_type == "VRAM" and group.dst_memory_type == "VRAM"
                for group in write_meta.transfer_groups
            )
        ):
            job = self._fabric.prepare(write_meta, make_agent_request)
            if job is not None:
                return job
        return make_agent_request()

    @nvtx_range("_deliver_kv_to_agent")
    def _deliver_kv_to_agent(self, write_meta: WriteMeta):
        assert write_meta.src_ptrs.size == write_meta.dst_ptrs.size == write_meta.sizes.size, (
            f"WriteMeta ptr/size mismatch for unique_rid={write_meta.unique_rid}"
        )

        owned = self._owns_task(write_meta.task)
        requires_drain = getattr(write_meta, "requires_destination_drain", False)
        # A bounce destination is settled with NOT_SUBMITTED when no write reaches it.
        settles_unsubmitted = not owned and requires_drain
        with self._sessions_lock:
            session = self._get_session(write_meta.unique_rid)
        if session is None:
            msg = (
                f"_deliver_kv_to_agent: TxSession {write_meta.unique_rid} not found or already GC'd"
            )
            logger.error(msg)
            if owned:
                write_meta.task.retire_unsubmitted_physical_operation(write_meta.peer_rank)
            write_meta.task.fail(RuntimeError(msg))
            if settles_unsubmitted:
                self._report_unsubmitted_kv(None, write_meta)
            return
        assert write_meta.slice_id is not None
        task = session.kv_tasks[write_meta.slice_id]
        timer = task._perf_timer
        if timer:
            timer.record_push_end(write_meta.peer_rank)
        # Hold session.lock to serialize the INIT→TRANSFERRING transition with
        # cancel(): prevents cancel_request() from freeing KV pages while a
        # worker is about to write into them.
        with session.lock:
            status = session.status
            if status in (SessionStatus.ERROR, SessionStatus.CANCELLED):
                should_abort = True
            else:
                if not owned:
                    task.status = TaskStatus.TRANSFERRING
                should_abort = False

        if should_abort:
            if settles_unsubmitted:
                task.fail(
                    RuntimeError(
                        f"session {write_meta.unique_rid} {status.value}, transfer aborted"
                    )
                )
                self._report_unsubmitted_kv(session, write_meta)
                return
            if getattr(session, "_routed_cancelled", False) is True:
                return
            logger.warning(
                f"_deliver_kv_to_agent: session {write_meta.unique_rid} already "
                f"in {status.value} state; sending FAILED to receiver"
            )
            # Task may have been enqueued after cancel() already iterated kv_tasks,
            # so its future was never set by cancel(). Set it here as a fallback.
            if owned:
                task.retire_unsubmitted_physical_operation(write_meta.peer_rank)
            task.fail(
                RuntimeError(f"session {write_meta.unique_rid} {status.value}, transfer aborted")
            )
            self._report_early_kv_failure(write_meta, owned)
            return

        agent_result = AgentResult.SUCCESS
        drained_failure = AgentResult.FAILED_QUIESCED if requires_drain else AgentResult.FAILED
        submitted_and_completed = False
        backend_submitted = False
        pending_bounce_status = None
        submission_callback: Optional[Callable[[], None]] = None
        if disagg_diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:

            def emit_submitted() -> None:
                nonlocal backend_submitted
                backend_submitted = True
                self._emit_kv_transfer_event("ctx_backend_submitted", write_meta)

            submission_callback = emit_submitted
        if write_meta.src_ptrs.size > 0:
            try:
                request = self._build_kv_request(write_meta, owned)
            except Exception as e:
                # Report the failure instead of letting it escape: without a result the receiver
                # waits until its transfer timeout. Nothing was submitted yet.
                logger.error(
                    f"_deliver_kv_to_agent: failed to build the KV transfer request for "
                    f"{write_meta.unique_rid} slice={write_meta.slice_id}: {e}"
                )
                if owned:
                    task.retire_unsubmitted_physical_operation(write_meta.peer_rank)
                task.fail(RuntimeError(f"failed to build the KV transfer request: {e}"))
                if settles_unsubmitted:
                    self._report_unsubmitted_kv(session, write_meta)
                    return
                self._report_early_kv_failure(write_meta, owned)
                return
            if timer:
                timer.record_transfer_start(write_meta.peer_rank)
            try:
                if disagg_diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
                    self._emit_kv_transfer_event(
                        "ctx_backend_submit_start", write_meta, include_transfer_entries=True
                    )

                transfer_finished, last_status = self._submit_transfer(
                    task,
                    write_meta.peer_rank,
                    request,
                    on_submitted=submission_callback,
                    agent_generation=write_meta.agent_generation,
                    kv_binding_version=getattr(write_meta, "kv_binding_version", 0),
                    session=session,
                )
                if transfer_finished:
                    submitted_and_completed = True
                    del request
                else:
                    agent_result = AgentResult.IN_DOUBT if owned else drained_failure
                    agent_name = getattr(self._agent, "name", "<?>")
                    detail = (
                        f"KV transfer agent failed: "
                        f"unique_rid={write_meta.unique_rid} "
                        f"slice={write_meta.slice_id} "
                        f"peer_rank={write_meta.peer_rank} "
                        f"peer_endpoint={write_meta.peer_endpoint} "
                        f"op={getattr(request, 'op', '?')} "
                        f"remote={getattr(request, 'remote_name', '?')} "
                        f"src_size={int(write_meta.src_ptrs.size)} "
                        f"dst_size={int(write_meta.dst_ptrs.size)} "
                        f"nixl_status={last_status} agent={agent_name}"
                    )
                    logger.error(detail)
                    error = RuntimeError(detail)
                    task.fail(error)
                    if self._fabric is not None:
                        # The peer may be gone: stop pinning its KV pool now rather than once idle.
                        self._fabric.unmap_peer(write_meta.peer_name, "had a write fail")
            except _DestinationDrainUnproven as error:
                logger.error(
                    f"KV write for {write_meta.unique_rid} still lacks bounce drain evidence: {error}"
                )
                agent_result = AgentResult.FAILED
                if requires_drain:
                    pending_bounce_status = error.status
                task.fail(RuntimeError(str(error)))
            except _TransferNotSubmittedError as error:
                routed_cancelled = getattr(session, "_routed_cancelled", False) is True
                if not routed_cancelled:
                    log = logger.debug if session.has_failed() else logger.error
                    log(
                        "KV transfer rejected before backend submission: "
                        f"unique_rid={write_meta.unique_rid} slice={write_meta.slice_id} "
                        f"peer_rank={write_meta.peer_rank}: {error}; cause={error.__cause__}"
                    )
                if settles_unsubmitted:
                    task.fail(error)
                    self._report_unsubmitted_kv(session, write_meta)
                    return
                if routed_cancelled:
                    return
                # Backend admission failed, so local resources are safe to retire.
                agent_result = drained_failure
                task.fail(error)
        elif owned:
            task.retire_unsubmitted_physical_operation(write_meta.peer_rank)
        if timer:
            timer.record_transfer_end(write_meta.peer_rank)
        if disagg_diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
            if backend_submitted and agent_result != AgentResult.IN_DOUBT:
                self._emit_kv_transfer_event(
                    "ctx_backend_complete",
                    write_meta,
                    outcome=("completed" if agent_result == AgentResult.SUCCESS else "failed"),
                )

        # Attested written bytes: only what was actually submitted to the
        # agent AND completed. The receiver checks the per-slice sum against
        # the byte total of its published destinations before admitting the
        # transferred range to KV block reuse (verified-range admission), so
        # this must reflect the completed submission, never intent — gate on
        # submitted_and_completed, not on agent_result, so a SUCCESS message
        # that did not come from a completed submit attests zero bytes.
        # Matches the perf timer's transfer-size accounting (kv_sizes.sum()
        # recorded in _build_kv_write_meta) but is populated even with perf
        # logging off.
        transfer_size = 0
        if submitted_and_completed and agent_result == AgentResult.SUCCESS:
            transfer_size = int(write_meta.sizes.sum())
        # Report every chunk so failures reach the receiver immediately.
        result_msg = _make_kv_result_msg(
            self._instance_rank,
            write_meta.unique_rid,
            write_meta.receiver_slice_id,
            write_meta.is_last_slice,
            agent_result,
            transfer_size=transfer_size,
            kv_result_report_token=write_meta.kv_result_report_token,
        )
        if agent_result == AgentResult.IN_DOUBT or pending_bounce_status is not None:
            self._retain_in_doubt_transfer(
                write_meta, result_msg, bounce_status=pending_bounce_status
            )
            return
        tracked = not owned and isinstance(session, TxSession)
        drained = requires_drain and agent_result == AgentResult.FAILED_QUIESCED
        if drained:
            # A failed task can retire while the result socket is blocked.
            self._remember_write_result(write_meta, result_msg)
        try:
            self._get_result_dealer(write_meta.peer_endpoint).send(result_msg)
        except Exception:
            if tracked:
                session._finish_kv_write(write_meta.peer_rank, final=drained, bounce=drained)
            raise
        # A bounce SUCCESS resolves only after the receiver's scatter ACK, so this
        # destination holds no access from this peer once the result is out.
        if tracked:
            self._send_peer_no_submission(
                write_meta,
                session._finish_kv_write(
                    write_meta.peer_rank,
                    final=agent_result != AgentResult.SUCCESS or write_meta.is_last_slice,
                    bounce=requires_drain,
                ),
            )

        with task.lock:
            task.transferred_count += 1
            count = task.transferred_count

        if count > write_meta.expected_transfers:
            session.set_exception(
                f"KV slice {write_meta.slice_id} received more than {write_meta.expected_transfers} transfers"
            )
        elif count == write_meta.expected_transfers:
            if task.is_done:
                task.status = TaskStatus.ERROR
                session.set_exception(
                    f"KV slice {write_meta.slice_id} task already resolved on completion"
                )
            else:
                task.complete()
                if all(t.status == TaskStatus.TRANSFERRED for t in session.kv_tasks):
                    session.transfer_end_time = tensorrt_llm.bindings.global_steady_clock_now()

        # Diagnostics must not delay authoritative completion or turn it into failure.
        try:
            if timer:
                timer.record_task_end(write_meta.peer_rank)
            ri = self._registrar.self_rank_info
            task.print_perf_info(write_meta.peer_rank, ri.instance_name, ri.instance_rank)
        except Exception as error:
            logger.warning(
                f"KV send perf logging failed for request {write_meta.unique_rid}: {error}"
            )

        logger.debug(
            f"deliver_kv_to_agent completed: unique_rid={write_meta.unique_rid}, "
            f"slice_id={write_meta.slice_id}, agent_result={agent_result}"
        )

    def _has_retired_aux_result(self, meta: WriteMeta) -> bool:
        token = meta.kv_result_report_token
        key = (
            meta.unique_rid,
            meta.peer_rank,
            token if meta.sleep_aware else None,
            MessageType.AUX_AGENT_RESULT,
        )
        with self._sessions_lock:
            saved = self._expired_bounce_requests.get(key)
        # Legacy cancellation keys omit the token, but the AUX frame always carries it.
        return saved is not None and saved[1][4] == token

    @nvtx_range("_deliver_aux_to_agent")
    def _deliver_aux_to_agent(self, write_meta: WriteMeta):
        owned = self._owns_task(write_meta.task)
        session = self._get_session(write_meta.unique_rid)
        if session is None:
            msg = f"_deliver_aux_to_agent: TxSession {write_meta.unique_rid} not found or already GC'd"
            if (
                not owned
                and write_meta.requires_destination_drain
                and self._has_retired_aux_result(write_meta)
            ):
                # Retirement already queued the result. Only cancellation needs to replay it.
                if not write_meta.task.is_done:
                    write_meta.task.fail(RuntimeError(msg))
                return
            logger.error(msg)
            if owned:
                write_meta.task.retire_unsubmitted_physical_operation(write_meta.peer_rank)
            write_meta.task.fail(RuntimeError(msg))
            if not owned:
                # Nothing was written; the receiver drops a report it already has.
                self._send_aux_failed(write_meta)
            return
        aux_task = session.aux_task
        assert aux_task is not None, f"aux_task is None for session {write_meta.unique_rid}"
        if not owned:
            with session.lock:
                peer = write_meta.peer_rank
                if (
                    getattr(session, "_routed_cancelled", False) is True
                    or peer in session._reported_aux_peer_ranks
                    or peer in session._direct_aux_started_peer_ranks
                ):
                    return
                session._direct_aux_started_peer_ranks.add(peer)
        timer = aux_task._perf_timer
        if timer:
            timer.record_push_end(write_meta.peer_rank)

        agent_result = AgentResult.SUCCESS
        pending_bounce_status = None
        if write_meta.src_ptrs.size > 0:
            try:
                request = Sender._make_agent_request(write_meta, device_id=self._device_id)
            except Exception as error:
                logger.error(
                    "_deliver_aux_to_agent: failed to build the auxiliary send "
                    f"request for {write_meta.unique_rid}: {error}"
                )
                if owned:
                    aux_task.retire_unsubmitted_physical_operation(write_meta.peer_rank)
                aux_task.fail(RuntimeError(f"build aux transfer request failed: {error}"))
                # An admitted operation normally makes this worker the only
                # eligible claimant. Keep the claim at the send boundary so
                # duplicate dispatch cannot publish contradictory evidence.
                if session._claim_aux_terminal_result(write_meta.peer_rank):
                    self._send_aux_failed(write_meta)
                return
            if timer:
                timer.record_transfer_start(write_meta.peer_rank)
            try:
                transfer_finished, last_status = self._submit_transfer(
                    aux_task,
                    write_meta.peer_rank,
                    request,
                    agent_generation=write_meta.agent_generation,
                    kv_binding_version=getattr(write_meta, "kv_binding_version", 0),
                    session=session,
                )
                if transfer_finished:
                    del request
                if not transfer_finished:
                    agent_result = AgentResult.IN_DOUBT if owned else AgentResult.FAILED
                    session.set_exception(f"aux transfer agent request failed: {last_status}")
            except _DestinationDrainUnproven as error:
                logger.error(
                    f"Aux write for {write_meta.unique_rid} still lacks bounce drain evidence: {error}"
                )
                agent_result = AgentResult.FAILED
                pending_bounce_status = error.status
                with session.lock:
                    # The scatter may still write the slot; keep its peer in flight.
                    session._aux_held_peer_ranks.add(write_meta.peer_rank)
                session.set_exception(f"aux transfer agent request failed: {error}")
            except _TransferNotSubmittedError as error:
                if getattr(session, "_routed_cancelled", False) is True:
                    # Cancellation skipped this started peer's claim; only this
                    # worker can tell the receiver that its slot was never written.
                    if session._claim_aux_terminal_result(write_meta.peer_rank):
                        self._send_aux_failed(write_meta)
                    self._settle_peer_after_aux(session, write_meta.peer_rank)
                    return
                log = logger.debug if session.has_failed() else logger.error
                log(
                    "Aux transfer rejected before backend submission: "
                    f"unique_rid={write_meta.unique_rid} peer_rank={write_meta.peer_rank}: "
                    f"{error}; cause={error.__cause__}"
                )
                agent_result = AgentResult.FAILED
                aux_task.fail(error)
            if timer:
                timer.record_transfer_end(write_meta.peer_rank)
        elif owned:
            aux_task.retire_unsubmitted_physical_operation(write_meta.peer_rank)

        # An admitted operation normally makes this worker the only eligible
        # claimant. Keep the claim at the send boundary so future cleanup-path
        # changes cannot publish contradictory evidence.
        if session._claim_aux_terminal_result(write_meta.peer_rank):
            if agent_result == AgentResult.IN_DOUBT:
                self._retain_in_doubt_transfer(
                    write_meta,
                    _make_aux_result_msg(
                        self._instance_rank,
                        write_meta.unique_rid,
                        agent_result,
                        kv_result_report_token=write_meta.kv_result_report_token,
                    ),
                )
                return
            if pending_bounce_status is not None:
                # The receiver may reuse the slot on this writer's FAILED, so it
                # is sent only once the remote scatter has drained.
                self._retain_in_doubt_transfer(
                    write_meta, None, bounce_status=pending_bounce_status, session=session
                )
                return
            if agent_result == AgentResult.FAILED:
                self._send_aux_failed(write_meta)
            else:
                message = _make_aux_result_msg(
                    self._instance_rank,
                    write_meta.unique_rid,
                    agent_result,
                    kv_result_report_token=write_meta.kv_result_report_token,
                    first_gen_log_probs=getattr(session, "_first_gen_log_probs", None),
                )
                try:
                    self._get_result_dealer(write_meta.peer_endpoint).send(message)
                except Exception:
                    if getattr(write_meta, "requires_destination_drain", False):
                        self._remember_write_result(write_meta, message)
                    raise
            if not owned:
                self._settle_peer_after_aux(session, write_meta.peer_rank)

        if agent_result == AgentResult.IN_DOUBT:
            return

        with aux_task.lock:
            aux_task._transfer_count += 1
            count = aux_task._transfer_count

        if count == write_meta.expected_transfers:
            if aux_task.is_done:
                aux_task.status = TaskStatus.ERROR
                session.set_exception("aux task already resolved on completion")
            else:
                aux_task.complete()
        elif count > write_meta.expected_transfers:
            session.set_exception(
                f"aux task received more than {write_meta.expected_transfers} transfers"
            )

        try:
            if timer:
                timer.record_task_end(write_meta.peer_rank)
            ri = self._registrar.self_rank_info
            aux_task.print_perf_info(write_meta.peer_rank, ri.instance_name, ri.instance_rank)
        except Exception as error:
            logger.warning(
                f"AUX send perf logging failed for request {write_meta.unique_rid}: {error}"
            )

    @staticmethod
    def _pair_ordinals(
        src_block_ids: np.ndarray,
        dst_block_ids: np.ndarray,
        dst_start_block: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pair src/dst positional block tables ordinal by ordinal.

        Both tables are indexed by block ordinal (see Chunk); an entry is -1
        where that side has nothing to offer/accept. A block moves only where
        both sides hold it, so a sender that has not evicted yet, a receiver
        that already reused a prefix, a receiver with a wider speculative
        window, or a sender chunk that blanks everything outside its range all
        fall out of the same intersection without any per-case arithmetic.
        Ordinals below ``dst_start_block`` are excluded as well.
        """
        idx = Sender._paired_ordinals(src_block_ids, dst_block_ids, dst_start_block)
        return src_block_ids[idx], dst_block_ids[idx]

    @staticmethod
    def _paired_ordinals(
        src_block_ids: np.ndarray,
        dst_block_ids: np.ndarray,
        dst_start_block: int = 0,
    ) -> np.ndarray:
        """Table positions where both sides hold a block (see ``_pair_ordinals``)."""
        if src_block_ids.size != dst_block_ids.size:
            raise ValueError(
                f"positional block tables differ in length: src={src_block_ids.size} "
                f"dst={dst_block_ids.size}; both sides must span the same prompt"
            )
        mask = (src_block_ids >= 0) & (dst_block_ids >= 0)
        if dst_start_block > 0:
            mask[:dst_start_block] = False
        return np.flatnonzero(mask)

    @staticmethod
    def _ring_position_ranges(
        global_ordinals: np.ndarray,
        tokens_per_block: int,
        end_position: int,
        retained_positions: int,
    ) -> list[tuple[int, int]]:
        """Most recent positions each ring page holds at ``end_position``.

        A ring page holds only the positions of its own block, and of those
        only the last ``retained_positions`` before ``end_position`` survive
        in both rings.
        """
        first = max(0, end_position - retained_positions)
        ranges = []
        for ordinal in global_ordinals:
            start = max(first, int(ordinal) * tokens_per_block)
            end = min(end_position, (int(ordinal) + 1) * tokens_per_block)
            ranges.append((start, max(start, end)))
        return ranges

    @nvtx_range("_build_kv_write_meta")
    def _build_kv_write_meta(self, task: KVSendTask, req_info: RecvReqInfo) -> WriteMeta:
        peer_ri = self._registrar.get_peer_rank_info(req_info.instance_name, req_info.instance_rank)
        self_ri = self._registrar.self_rank_info
        token_range = task._chunk.token_range
        # Only a piece short of the whole prompt runs the chunk projection below, and that is the
        # part with no answer under CP; a sole piece covering everything takes the untouched path.
        is_partial = token_range.start > 0 or token_range.end < task._prompt_len
        if is_partial and (self_ri.cp_size > 1 or peer_ri.cp_size > 1):
            raise ValueError(
                "enable_pipelined_transfer is not supported with context parallelism "
                f"(sender cp_size={self_ri.cp_size}, receiver cp_size={peer_ri.cp_size})"
            )
        timer = task._perf_timer
        if timer:
            timer.record_prepare_args_start(peer_ri.instance_rank)
        targets = self._registrar.get_peer_overlap(peer_ri, peer_ri.dp_rank)
        expected_transfers = len(targets.ranks)
        # Recorded on the task as well: the count on the write meta settles the task, while the
        # handle has to answer how many writes are still out after one of them has already failed.
        task.expected_transfers = expected_transfers

        # Aggregate fragment pointers from all matching pool pairs.
        # Each pool pair produces one or more region pairs (rp), each containing
        # a numpy array of src/dst pointers and a uniform bytes_per_region.
        src_frag_parts: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
        dst_frag_parts: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
        # Instead of calling np.full() per region pair to build a size array and
        # then np.concatenate() all of them, we record (count, bytes_per_region)
        # tuples and expand them once per memory-type pair.
        # For 48k+ items this avoids many small allocations in the hot loop.
        size_specs: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
        dst_device_id = peer_ri.device_id
        extractor = self._registrar.self_extractor
        peer_extractor = self._registrar.peer_extractor(
            peer_ri.instance_name, peer_ri.instance_rank
        )
        pool_mapping = self._registrar.get_pool_mapping(peer_ri)
        dst_block_ids_per_groups = req_info.block_ids_per_layer_groups
        src_block_ids_per_groups = task._chunk.block_ids_per_layer_groups

        # Aggregate fragments from all matching pools using numpy concatenation.
        # Send ownership is per pool: replicated pools elect one fan-in
        # owner, sharded pools keep head-duplication routing.
        for (self_lg, self_pi), (peer_lg, peer_pi) in pool_mapping.items():
            if (self_lg, self_pi) in task._chunk.excluded_pool_views:
                continue
            if not self._registrar.should_send_pool(targets, peer_ri, self_lg, self_pi):
                continue

            lg_info = extractor.page_table.layer_groups[self_lg]
            src_block_ids = src_block_ids_per_groups[self_lg]
            dst_block_ids = dst_block_ids_per_groups[peer_lg]

            ring_blocks = None
            # Extract regions: STATE = per-layer ptrs, PAGED = per-block ptrs
            if lg_info.kind == CacheKind.STATE:
                if src_block_ids.size == 0 or dst_block_ids.size == 0:
                    continue
                src_region = extractor.extract_slot(int(src_block_ids[0]), self_lg, self_pi)
                dst_region = peer_extractor.extract_slot(int(dst_block_ids[0]), peer_lg, peer_pi)
            else:
                src_block_ids = np.asarray(src_block_ids, dtype=np.int64)
                dst_block_ids = np.asarray(dst_block_ids, dtype=np.int64)
                # Head-sharded drafts keep every retained position of their local heads.
                helix_stride = (
                    peer_ri.cp_size > 1
                    and self_ri.cp_size == 1
                    and not is_standalone_draft_group(lg_info)
                )
                if helix_stride:
                    # Helix: the receiver owns global blocks [cp_rank::cp_size]
                    # (same protocol as partition_context_for_helix), so its
                    # table is the strided subset of ours; block reuse is
                    # rejected under helix.
                    src_block_ids = src_block_ids[peer_ri.cp_rank :: peer_ri.cp_size]
                tpb = extractor.page_table.tokens_per_block
                dst_start_block = (
                    req_info.dst_start_token // tpb if req_info.dst_start_token is not None else 0
                )
                # Both tables are positional (index == block ordinal, -1 == not
                # held), so pairing is a plain intersection: SWA eviction, prefix
                # reuse, and pipelined chunk bounds are all already encoded as
                # holes by whichever side owns that state.
                paired = Sender._paired_ordinals(
                    src_block_ids, dst_block_ids, dst_start_block=dst_start_block
                )
                src_block_ids, dst_block_ids = src_block_ids[paired], dst_block_ids[paired]
                if src_block_ids.size == 0:
                    continue
                src_region = extractor.extract(src_block_ids, self_lg, self_pi)
                dst_region = peer_extractor.extract(dst_block_ids, peer_lg, peer_pi)
                ring_blocks = (paired, helix_stride, tpb)

            # Map and collect fragments (same for all layer types)
            mapper = self._registrar.get_kv_map(peer_ri, (self_lg, self_pi), (peer_lg, peer_pi))
            if isinstance(mapper, RingMapper):
                if ring_blocks is None:
                    raise ValueError("Ring mapping requires a paged cache group")
                paired, helix_stride, tpb = ring_blocks
                # A ring holds positions, not a region: move the positions both
                # rings retain at the end of this piece into each side's slots.
                global_ordinals = (
                    paired * peer_ri.cp_size + peer_ri.cp_rank if helix_stride else paired
                )
                region_pair = mapper.map_positions(
                    src_region.memory.ptrs,
                    dst_region.memory.ptrs,
                    Sender._ring_position_ranges(
                        global_ordinals,
                        tpb,
                        int(token_range.end),
                        mapper.retained_positions,
                    ),
                )
            else:
                region_pair = mapper.map(src_region, dst_region)
            region_pairs = region_pair if isinstance(region_pair, list) else [region_pair]
            src_view = lg_info.pool_views[self_pi]
            dst_view = peer_extractor.page_table.layer_groups[peer_lg].pool_views[peer_pi]
            memory_types = (
                get_physical_pool(extractor.page_table, self_lg, src_view.pool_idx).memory_type,
                get_physical_pool(
                    peer_extractor.page_table, peer_lg, dst_view.pool_idx
                ).memory_type,
            )
            for rp in region_pairs:
                if rp.src.memory.ptrs.size == 0:
                    continue
                src_frag_parts[memory_types].append(rp.src.memory.ptrs)
                dst_frag_parts[memory_types].append(rp.dst.memory.ptrs)
                size_specs[memory_types].append(
                    (rp.src.memory.ptrs.size, rp.src.memory.bytes_per_region)
                )

        transfer_groups = []
        if src_frag_parts:
            src_frags = np.concatenate([p for parts in src_frag_parts.values() for p in parts])
            dst_frags = np.concatenate([p for parts in dst_frag_parts.values() for p in parts])
            # Build the kv_sizes array in one shot: np.repeat expands each
            # bytes_per_region value by its count, e.g.:
            #   values=[4096, 8192], counts=[100, 200]
            #   → [4096]*100 ++ [8192]*200
            counts, values = zip(*(spec for specs in size_specs.values() for spec in specs))
            kv_sizes = np.repeat(np.array(values, dtype=np.int64), counts)
            start = 0
            for (src_type, dst_type), specs in size_specs.items():
                stop = start + sum(count for count, _ in specs)
                transfer_groups.append(_TransferGroup(src_type, dst_type, start, stop))
                start = stop
        else:
            src_frags = np.array([], dtype=np.int64)
            dst_frags = np.array([], dtype=np.int64)
            kv_sizes = np.array([], dtype=np.int64)

        if timer:
            timer.record_prepare_args_end(peer_ri.instance_rank)
        transfer_bytes = None
        if timer is not None or disagg_diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
            transfer_bytes = _capture_transfer_bytes(kv_sizes, timer, peer_ri.instance_rank)

        return WriteMeta(
            task=task,
            src_ptrs=src_frags,
            dst_ptrs=dst_frags,
            sizes=kv_sizes,
            dst_device_id=dst_device_id,
            expected_transfers=expected_transfers,
            peer_name=peer_ri.instance_name + str(peer_ri.instance_rank),
            peer_rank=peer_ri.instance_rank,
            peer_endpoint=peer_ri.self_endpoint,
            unique_rid=task._unique_rid,
            slice_id=task.slice_id,
            receiver_slice_id=req_info.slice_id if req_info.slice_id is not None else 0,
            is_last_slice=task._chunk.is_last,
            transfer_groups=tuple(transfer_groups),
            kv_result_report_token=req_info.kv_result_report_token,
            kv_binding_version=getattr(req_info, "kv_binding_version", 0),
            requires_destination_drain=req_info.wants_no_submission_result,
            sleep_aware=req_info.sleep_aware,
            transfer_bytes=transfer_bytes,
        )

    def _build_aux_write_meta(self, task: AuxSendTask, req_info: RecvReqInfo) -> WriteMeta:
        peer_ri = self._registrar.get_peer_rank_info(req_info.instance_name, req_info.instance_rank)
        timer = task._perf_timer
        if timer:
            timer.record_prepare_args_start(peer_ri.instance_rank)
        expected_transfers = len(self._registrar.get_peer_overlap(peer_ri, peer_ri.dp_rank).ranks)

        src_ptrs = np.array([], dtype=np.int64)
        dst_ptrs = np.array([], dtype=np.int64)
        sizes = np.array([], dtype=np.int64)
        if self._registrar.should_send_aux(peer_ri):
            src_aux_meta = self._registrar.self_rank_info.aux_meta
            peer_aux_meta = peer_ri.aux_meta
            assert src_aux_meta is not None
            assert peer_aux_meta is not None
            peer_slot = req_info.aux_slot
            assert peer_slot is not None, f"aux_slot is None for request {req_info.unique_rid}"
            assert task._slot is not None
            layout = self._registrar.get_aux_transfer_layout(
                peer_ri.instance_name, peer_ri.instance_rank
            )
            if layout is None:
                layout = build_aux_transfer_layout(src_aux_meta, peer_aux_meta)
                self._registrar.cache_aux_transfer_layout(
                    peer_ri.instance_name, peer_ri.instance_rank, layout
                )
            src_ptrs = layout.src_base_ptrs + layout.src_item_sizes * task._slot
            dst_ptrs = layout.dst_base_ptrs + layout.dst_item_sizes * peer_slot
            sizes = layout.src_item_sizes

        if timer:
            timer.record_prepare_args_end(peer_ri.instance_rank)
            timer.record_transfer_sizes(
                peer_ri.instance_rank, int(sizes.sum()) if sizes.size > 0 else 0, src_ptrs.size
            )

        return WriteMeta(
            task=task,
            src_ptrs=src_ptrs,
            dst_ptrs=dst_ptrs,
            sizes=sizes,
            expected_transfers=expected_transfers,
            peer_name=req_info.instance_name + str(req_info.instance_rank),
            peer_rank=req_info.instance_rank,
            peer_endpoint=peer_ri.self_endpoint,
            unique_rid=task._unique_rid,
            meta_type=WriteMetaType.AUX,
            requires_destination_drain=req_info.wants_no_submission_result,
            sleep_aware=req_info.sleep_aware,
            kv_result_report_token=req_info.kv_result_report_token,
            kv_binding_version=getattr(req_info, "kv_binding_version", 0),
        )

    def dispatch_task(
        self,
        task: KVSendTask | AuxSendTask,
        req_info_snapshot: Optional[dict] = None,
    ):
        # req_info_snapshot may be pre-fetched under session.lock by the caller to keep the
        # critical section small.  When not provided, we fetch it here (legacy / standalone path).
        if req_info_snapshot is None:
            req_info_snapshot = dict(self._get_req_info(task._unique_rid) or {})
        first_error: Optional[Exception] = None
        for info in req_info_snapshot.values():
            try:
                self._dispatch_task_to_peer(task, info)
            except Exception as error:
                if not self._owns_task(task):
                    raise
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error

    def _refuse_mismatched_publication(
        self,
        task: KVSendTask | AuxSendTask,
        info: RecvReqInfo,
        session: Optional["TxSession"] = None,
    ) -> bool:
        """Refuse a publication whose schedule style or prompt_embeds differ from the sender's.

        The two phases of a request must share a schedule style, so the sender
        refuses a publication of the other style. A context_first sender never
        writes the auxiliary first token a generation_first receiver waits for.
        A generation_first sender could write its first token into an auxiliary
        slot that a context_first receiver has already freed. A
        generation_first sender also refuses a peer whose prompt_embeds differ.
        Absent prompt_embeds on one side only is a mismatch. The first refusal
        of a peer reports a terminal failure to it and fails the session.

        Args:
            task: The task about to be written to ``info``.
            info: The receiver's publication.
            session: The task's session, which the caller passes when it may
                already be retired; otherwise it is looked up.

        Returns:
            Whether ``info`` was refused, in which case nothing may be written to it.
        """
        sender_context_first = task._params.schedule_style != DisaggScheduleStyle.GENERATION_FIRST
        if sender_context_first and info.context_first:
            # A matching context_first pair has no digests to compare.
            return False
        schedule_mismatch = sender_context_first != info.context_first
        if session is None:
            with self._sessions_lock:
                session = self._get_session(task._unique_rid)
        if not isinstance(session, TxSession):
            return False
        if not schedule_mismatch and info.prompt_embeds_digest == session._prompt_embeds_digest:
            return False
        include_aux: Optional[bool] = None
        with session.lock:
            first = info.instance_rank not in session._refused_peer_ranks
            if first:
                session._refused_peer_ranks.add(info.instance_rank)
                include_aux = session._claim_mismatched_aux_locked(
                    info, session._claim_unwritten_peer_failure_locked(info)
                )
        if not first:
            return True
        if schedule_mismatch and sender_context_first:
            detail = "context_first context request, generation_first generation request"
        elif schedule_mismatch:
            detail = "generation_first context request, context_first generation request"
        elif session._prompt_embeds_digest is None:
            detail = "only the generation request carries prompt_embeds"
        elif info.prompt_embeds_digest is None:
            detail = "only the context request carries prompt_embeds"
        else:
            detail = "the two requests carry different prompt_embeds"
        reason = (
            f"{'schedule_style' if schedule_mismatch else 'prompt_embeds'} mismatch for "
            f"disagg_request_id={session.disagg_request_id}: {detail} "
            f"(generation peer {info.instance_name} rank {info.instance_rank})"
        )
        logger.error(reason)
        if include_aux is not None:
            if info.wants_no_submission_result:
                self._remember_bounce_settlement(info)
            self._send_failed_result_to_receiver(
                info, include_aux=include_aux, defer_to_worker=True
            )
        session.set_exception(reason)
        return True

    def _dispatch_task_to_peer(
        self,
        task: KVSendTask | AuxSendTask,
        info: RecvReqInfo,
        session: Optional["TxSession"] = None,
    ) -> None:
        if self._refuse_mismatched_publication(task, info, session):
            return
        owned = False
        if self._owns_task(task):
            admission = self._begin_task_operation(task, info.instance_rank)
            if admission is None:
                return
            if not admission:
                self._send_failed_task_result_to_receiver(task, info)
                return
            owned = True
        try:
            if (
                owned
                and getattr(self, "_context_first_ownership", False)
                and task._params.schedule_style == DisaggScheduleStyle.CONTEXT_FIRST
            ):
                peer = self._registrar.get_peer_rank_info(info.instance_name, info.instance_rank)
                validate_context_first_peer(self._registrar.self_rank_info, peer)
            if task._perf_timer is not None:
                task._perf_timer.record_task_start(info.instance_rank)
            trans_meta = (
                self._build_kv_write_meta(task, info)
                if isinstance(task, KVSendTask)
                else self._build_aux_write_meta(task, info)
            )
            if task._perf_timer is not None:
                task._perf_timer.record_push_start(trans_meta.peer_rank)
            self._enqueue(trans_meta)
        except Exception:
            if owned:
                task.retire_unsubmitted_physical_operation(info.instance_rank)
            # The receiver counts on one terminal result from every writer it
            # asked; without it the request would wait out its transfer timeout.
            self._send_failed_task_result_to_receiver(task, info)
            raise

    def _start_listener(self):
        def handle_message(messages: list[bytes]):
            send_id = messages[0]
            msg = messages[1:]
            match msg[0]:
                case MessageType.TERMINATION:
                    return False
                case MessageType.REQUEST_DATA:
                    try:
                        self._respond_with_kv(send_id, msg)
                    except Exception as e:
                        logger.error(f"Sender: error handling REQUEST_DATA: {e}")
                case MessageType.KV_WRITER_IDENTITY:
                    if len(msg) == 3 and len(msg[1]) == 32:
                        expected = writer_proof(
                            self._rank_info_auth_key, msg[1], self.endpoint, b"", b""
                        )
                        if hmac.compare_digest(msg[2], expected):
                            info = self._registrar.self_rank_info
                            name, rank = (
                                info.instance_name.encode(),
                                str(info.instance_rank).encode(),
                            )
                            proof = writer_proof(
                                self._rank_info_auth_key, msg[1], self.endpoint, name, rank
                            )
                            try:
                                self._messenger.send([send_id, name, rank, proof])
                            except zmq.ZMQError as error:
                                logger.warning(
                                    f"Failed to answer KV writer identity probe: {error}"
                                )
                case MessageType.REGISTER_RANK_INFO:
                    try:
                        self._register_peer_rank(send_id, msg)
                    except Exception as e:
                        logger.error(f"Sender: error handling REGISTER_RANK_INFO: {e}")
                case MessageType.CANCEL_SESSION:
                    try:
                        self._handle_cancel_session(msg, send_id)
                    except Exception as e:
                        logger.error(f"Sender: error handling CANCEL_SESSION: {e}")
                case _:
                    logger.error(f"Sender received unknown message type: {msg[0]}")

        self._messenger.start_listener(handle_message)

    _shared_ucx_progress = False

    def _send_register_rank_reply(self, send_id: bytes, reply: bytes) -> None:
        if not send_id:
            return
        messenger = getattr(self, "_messenger", None)
        if messenger is not None:
            try:
                messenger.send([send_id, reply])
            except Exception as e:
                logger.warning(f"Sender: failed to send REGISTER_RANK_INFO reply: {e}")

    def _register_peer_rank(self, send_id: bytes, message: list[bytes]):
        reply = MessageType.REGISTER_RANK_INFO_RETRYABLE_ERROR
        ack = None
        try:
            if self._shutdown_requested:
                return
            version = 0
            if len(message) != 2:
                version = PeerBindingRefresh.verify(
                    message, self._rank_info_auth_key, self.endpoint
                )
                if version is None:
                    reply = MessageType.REGISTER_RANK_INFO_ERROR
                    return
            refresh_enabled = (
                getattr(self, "_peer_refresh_enabled", False)
                or getattr(self, "_recover_agent", None) is not None
            )
            if version and not refresh_enabled:
                reply = MessageType.REGISTER_RANK_INFO_ERROR
                return
            ack = PeerBindingRefresh.ack(version)
            try:
                ri: RankInfo = RankInfo.from_bytes(message[1])
            except ValueError:
                reply = MessageType.REGISTER_RANK_INFO_ERROR
                raise
            if (
                getattr(ri, "shared_ucx_progress", None) is True
                and self._shared_ucx_progress
                and refresh_enabled
            ):
                ack += PeerBindingRefresh.SHARED_PROGRESS
            challenge = getattr(ri, "writer_challenge", None)
            if isinstance(challenge, bytes):
                local = self._registrar.self_rank_info
                ack = writer_registration_ack(
                    self._rank_info_auth_key,
                    challenge,
                    ack,
                    self.endpoint,
                    local.instance_name,
                    local.instance_rank,
                )
            agent_name = ri.instance_name + str(ri.instance_rank)
            logger.debug(f"Loading remote transfer agent descriptor for peer '{agent_name}'")
            # NIXL serializes descriptor load against submit internally. This lock
            # closes the load-vs-shutdown window. Native direct senders also use
            # peer leases to drain writes before replacing connection metadata.
            with self._loaded_remote_agents_lock:
                if self._shutdown_requested or self._sleep_fenced:
                    return
                torch.cuda.set_device(self._device_id)
                CUASSERT(cudart.cudaSetDevice(self._device_id))
                if not self._peer_kv_bindings.accepts(agent_name, version, ri.transfer_engine_info):
                    return
                if version and (self._agent_failed or self._peer_transfer_counts.get(agent_name)):
                    return
                # A resident peer can accumulate UCX sockets even if it never sleeps.
                if version and (
                    agent_name not in self._loaded_remote_agents
                    or self._remote_agent_descriptors.get(agent_name) != ri.transfer_engine_info
                    or agent_name in self._deferred_remote_agents
                ):
                    if error := kv_refresh_fd_error():
                        logger.error(f"Cannot refresh peer {agent_name}: {error}")
                        return
                self._note_peer_heard(agent_name)
                try:
                    self._registrar.register(ri.instance_name, ri.instance_rank, ri)
                except ValueError:
                    reply = MessageType.REGISTER_RANK_INFO_ERROR
                    raise
                if version:
                    self._peer_kv_bindings.record(agent_name, version, ri.transfer_engine_info)
                self.__dict__.setdefault("_peer_instance_names", {})[agent_name] = ri.instance_name
                if self._fabric is not None:
                    # The fabric mapping is independent of the transfer-agent descriptor, which may
                    # load later (deferred refresh) or already be current.
                    self._fabric.add_peer(agent_name, ri.fabric_export)
                peer_supports_bounce = getattr(self._agent, "peer_supports_bounce", None)
                bounce_peer = (
                    getattr(self._agent, "bounce_enabled", False) is True
                    and agent_name in self._loaded_remote_agents
                    and (peer_supports_bounce is None or peer_supports_bounce(agent_name) is True)
                )
                if not refresh_enabled or bounce_peer:
                    loaded = agent_name in self._loaded_remote_agents
                    if version and self._deferred_remote_agents.pop(agent_name, None) is not None:
                        self._forget_peer_disconnect_locked(agent_name)
                    if (
                        (bounce_peer or version)
                        and loaded
                        and (
                            self._remote_agent_descriptors.get(agent_name)
                            == ri.transfer_engine_info
                        )
                    ):
                        reply = ack
                        return
                    if version:
                        self._deferred_remote_agents[agent_name] = (ri.transfer_engine_info, 0.0)
                        if loaded:
                            self._agent.invalidate_remote_agent(agent_name)
                            self._loaded_remote_agents.remove(agent_name)
                        self._remote_agent_descriptors.pop(agent_name, None)
                    self._agent.load_remote_agent(agent_name, ri.transfer_engine_info)
                    if version:
                        del self._deferred_remote_agents[agent_name]
                    self._loaded_remote_agents.add(agent_name)
                    if refresh_enabled or version:
                        self._remote_agent_descriptors[agent_name] = ri.transfer_engine_info
                else:
                    descriptor = ri.transfer_engine_info
                    pending = self._deferred_remote_agents.get(agent_name)
                    if (
                        pending is not None
                        or self._remote_agent_descriptors.get(agent_name) != descriptor
                    ):
                        if pending is None or pending[0] != descriptor:
                            self._deferred_remote_agents[agent_name] = (descriptor, 0.0)
                            # Earlier failures describe a descriptor the peer replaced.
                            getattr(self, "_peer_load_failures", {}).pop(agent_name, None)
                            disconnects = getattr(self, "_peer_disconnect_failures", None)
                            if disconnects is not None:
                                disconnects.pop(agent_name, None)
                            getattr(self, "_peer_disconnect_heard_seq", {}).pop(agent_name, None)
                            if not any(
                                self._peer_instance_key(peer) == ri.instance_name
                                for peer in (disconnects or ())
                            ):
                                getattr(self, "_instance_disconnect_failures", {}).pop(
                                    ri.instance_name, None
                                )
                                getattr(self, "_instance_probe_hold_until", {}).pop(
                                    ri.instance_name, None
                                )
                        self._load_deferred_peer_locked(agent_name)
                    if version and (
                        agent_name in self._deferred_remote_agents
                        or agent_name not in self._loaded_remote_agents
                        or self._remote_agent_descriptors.get(agent_name) != descriptor
                    ):
                        return
            reply = ack
            logger.debug(
                f"Completed handling REGISTER_RANK_INFO for instance='{ri.instance_name}', rank={ri.instance_rank}"
            )
        finally:
            if reply == ack:
                timeout = getattr(ri, "receive_timeout_s", None)
                if timeout is not None and timeout > self._publication_ttl_s:
                    self._peer_timeouts[agent_name] = timeout
                else:
                    self._peer_timeouts.pop(agent_name, None)
            self._send_register_rank_reply(send_id, reply)

    @cached_property
    def _writer_rejections(
        self,
    ) -> OrderedDict[tuple[bytes, bytes, int, int, bytes], list[bytes]]:
        """Listener-only replies for publications addressed to a different writer."""
        return OrderedDict()

    def _handle_cancel_session(self, message: list[bytes], send_id: bytes | None = None):
        unique_rid = int(message[1])
        token = None
        if len(message) == 6:
            token = _check_kv_result_report_token(message[5])
            key = (message[4], message[2], int(message[3]), unique_rid, token)
            rejected = self._writer_rejections.get(key)
            if rejected is not None:
                if send_id is not None:
                    self._messenger.send([send_id, *rejected])
                return
            # Only the instance that accepted REQUEST_DATA can attest to its drain.
            if message[4] != self._registrar.self_rank_info.instance_name.encode():
                return
        elif len(message) not in (2, 4):
            return
        routed = len(message) in (4, 6)
        route = None
        marker = None
        if routed:
            rank = int(message[3])
            peer = self._registrar.get_peer_rank_info(message[2].decode(), rank)
            route = _SessionQuiescence(unique_rid, rank, peer.self_endpoint, token)
            marker = route
        unsubmitted = []
        kv_proof = aux_proof = None
        with self._sessions_lock:
            session = self._get_session(unique_rid)
            owned = (
                session._enforce_physical_ownership
                if session is not None
                else self.ownership_enabled(context_first=False)
            )
            # An explicit cancellation keeps its fence beyond the expiry bound.
            getattr(self, "_expired_publication_fences", {}).pop(unique_rid, None)
            if route is not None and (session is None or unique_rid in self._routed_cancels):
                proofs = getattr(self, "_expired_bounce_requests", {})
                key = (unique_rid, route.peer_rank, route.token)
                kv_proof = proofs.get((*key, MessageType.KV_AGENT_RESULT))
                aux_proof = proofs.get((*key, MessageType.AUX_AGENT_RESULT))
            if routed and not owned:
                self._routed_cancels.setdefault(unique_rid, time.monotonic())
            if session is None or owned or routed:
                self._pre_cancelled_rids.setdefault(unique_rid, True)
            if marker is not None:
                marker = self._reserve_session_quiescence_locked(marker)
            if (
                not owned
                and unique_rid not in self._sessions
                and unique_rid not in self._retired_rids
            ):
                with self._peer_requests_lock:
                    unsubmitted = list(self._peer_requests.get(unique_rid, {}).values())
        try:
            if session is not None:
                if owned:
                    session.cancel_local(by_peer=True)
                elif routed:
                    session.cancel_local(by_peer=True, routed=True)
                else:
                    session.cancel(by_peer=True)
        finally:
            if marker is not None:
                self._enqueue_session_quiescence(marker)
        for info in unsubmitted:
            if getattr(info, "wants_no_submission_result", False):
                if (
                    kv_proof is not None
                    and route is not None
                    and route.peer_rank == info.instance_rank
                    and kv_proof[1][2] == info.kv_result_report_token
                ):
                    # Replay the saved result below, once per publication.
                    continue
                self._send_no_submission(info)
            elif not routed:
                self._send_failed_result_to_receiver(
                    info, include_aux=info.aux_slot is not None and info.slice_id == 0
                )
        if route is not None:
            worker = hash((unique_rid, route.peer_rank)) % self._num_threads
            for proof in (kv_proof, aux_proof):
                if proof is not None:
                    self._send_task_queues[worker].put((route.endpoint, proof[1]))

    def _queue_session_quiescence(
        self, unique_rid: int, instance_name: str, instance_rank: int
    ) -> None:
        """Queue proof on the same worker/socket as this peer's piece results."""
        endpoint = self._registrar.get_peer_rank_info(instance_name, instance_rank).self_endpoint
        with self._sessions_lock:
            if unique_rid not in self._pre_cancelled_rids:
                return
            marker = self._reserve_session_quiescence_locked(
                _SessionQuiescence(unique_rid, instance_rank, endpoint)
            )
            if marker is not None:
                self._enqueue_session_quiescence(marker)

    def _reserve_session_quiescence_locked(
        self, marker: _SessionQuiescence
    ) -> Optional[_SessionQuiescence]:
        # A tokenless ACK cannot settle a tagged cancel, even on the same FIFO.
        if getattr(self, "_quiescence_closed", False) or marker in self._pending_session_quiescence:
            return None
        self._pending_session_quiescence.add(marker)
        return marker

    def _enqueue_session_quiescence(self, marker: _SessionQuiescence) -> None:
        key = (marker.unique_rid, marker.peer_rank)
        self._send_task_queues[hash(key) % self._num_threads].put(marker)

    def _send_session_quiesced(self, marker: _SessionQuiescence) -> bool:
        """Acknowledge a fenced, drained session; return False to retry later.

        Called only by the ordered worker, after earlier queued piece reports.
        Session absence is safe only with the persistent admission fence. An
        existing session must also prove that all KV and AUX accesses drained.
        """
        key = (marker.unique_rid, marker.peer_rank)
        with self._sessions_lock:
            if marker.unique_rid not in self._pre_cancelled_rids:
                return False
            session = self._get_session(marker.unique_rid)
        if session is not None:
            with session.lock:
                if not session.has_failed() or not session.resources_drained():
                    return False
        if any(
            (task._unique_rid, rank) == key
            for _, task, rank, _ in getattr(self, "_unreleased_statuses", ())
        ):
            return False
        thread_idx = hash(key) % self._num_threads
        if any(
            pending.write_meta.unique_rid == marker.unique_rid
            and pending.write_meta.peer_rank == marker.peer_rank
            for pending in self._pending_settlements[thread_idx].values()
        ):
            return False
        message = [
            MessageType.SESSION_QUIESCED,
            str(self._instance_rank).encode("ascii"),
            str(marker.unique_rid).encode("ascii"),
        ]
        if marker.token is not None:
            message.append(marker.token)
        try:
            sent = self._get_or_connect_thread_dealer(marker.endpoint).try_send(message)
        except Exception as error:
            logger.warning(f"Failed to acknowledge fenced session {marker.unique_rid}: {error}")
            sent = False
        if not sent:
            if self.ownership_enabled(context_first=True):
                return False
            # No local access remains. Retry on the same worker and socket.
            self._send_task_queues[thread_idx].put((marker.endpoint, message))
        with self._sessions_lock:
            self._pending_session_quiescence.discard(marker)
        return True

    @nvtx_range("_respond_with_kv")
    def _respond_with_kv(self, send_id: bytes, message: list[bytes]):
        try:
            info: RecvReqInfo = RecvReqInfo.from_bytes(message[1])
        except OlderReleaseRequestError as error:
            # Answer instead of dropping, or the generation server waits out kv_transfer_timeout_ms.
            info = error.req_info
            logger.error_once(
                f"Failing every request from generation server {info.instance_name} rank "
                f"{info.instance_rank}: it runs an older TensorRT-LLM release. Context and "
                "generation servers must run the same release. Each rejected request is logged "
                "at DEBUG.",
                key=("older_release_request", info.instance_name, info.instance_rank),
            )
            logger.debug(str(error))
            self._send_failed_result_to_receiver(info)
            return
        if len(message) not in (3, 4):
            raise ValueError("REQUEST_DATA must carry a KV result report token")
        info.kv_result_report_token = _check_kv_result_report_token(message[2])
        if len(message) == 4:
            local = self._registrar.self_rank_info
            writer, rank = msgpack.unpackb(message[3], raw=False)
            if (writer, rank) != (local.instance_name, local.instance_rank):
                # A replacement has no reverse registration. Reply on the
                # publication socket, using the intended rank and its token.
                rejection = _make_kv_result_msg(
                    rank,
                    info.unique_rid,
                    info.slice_id or 0,
                    True,
                    AgentResult.NOT_SUBMITTED,
                    kv_result_report_token=info.kv_result_report_token,
                )
                # Record only this refused publication, before the first reply
                # can be lost. A reconnect can change the ROUTER identity.
                key = (
                    writer.encode(),
                    info.instance_name.encode(),
                    info.instance_rank,
                    info.unique_rid,
                    info.kv_result_report_token,
                )
                replies = self._writer_rejections
                # A replacement has no registered receive deadline. Bound the
                # exact-token reply cache by count, independent of local timeouts.
                replies[key] = rejection
                replies.move_to_end(key)
                if len(replies) > self._MAX_DEFERRED_RESULTS:
                    replies.popitem(last=False)
                self._messenger.send([send_id, *rejection])
                return
            info.sleep_aware = True
        agent_name = info.instance_name + str(info.instance_rank)
        self._record_receive_budget(info.unique_rid, agent_name)
        if not self._peer_kv_bindings.matches_publication(agent_name, info.kv_binding_version):
            if info.sleep_aware:
                self._send_no_submission(info)
            else:
                self._send_failed_result_to_receiver(
                    info, include_aux=info.aux_slot is not None and info.slice_id == 0
                )
            return
        self._note_peer_heard(agent_name)
        # _sessions_lock prevents a race between session lookup and req_info save.
        # session.lock atomically saves peer info and snapshots tasks against send().
        received_timestamp = None
        if disagg_diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
            with disagg_diagnostics.suppress_diagnostic_errors():
                received_timestamp = disagg_diagnostics.capture_timestamp()
        with self._sessions_lock:
            session = self._get_session(info.unique_rid)
            pre_cancelled = info.unique_rid in self._pre_cancelled_rids
            expired_publication = info.unique_rid in getattr(
                self, "_expired_publication_fences", ()
            )
            owned = self.ownership_enabled(info.context_first)
            fenced = pre_cancelled and (
                owned
                or (
                    info.unique_rid in getattr(self, "_routed_cancels", ())
                    and (not expired_publication or info.wants_no_submission_result)
                )
            )
            rejected_publication = False
            if fenced and info.wants_no_submission_result:
                rejected_publication = not self._has_peer_publication_locked(
                    info.unique_rid, info.instance_rank
                )
            sleep_fenced = self._sleep_fenced
            refused = False
            retired = False
            retry_of_live_session = False
            silent_expired = False
            if (session is None and not fenced) or (rejected_publication and expired_publication):
                # A retried generation request carries a fresh unique_rid, so the
                # context-side id names the retired session as well.
                retired = (
                    info.unique_rid in self._retired_rids
                    or info.sender_req_id in self._retired_rids
                )
                # The session it names may also still be live. Serving it would
                # need every reply keyed by the receiver's id and could write the
                # same pieces to two attempts, so it is refused rather than parked.
                retry_of_live_session = (
                    info.sender_req_id != info.unique_rid
                    and self._get_session(info.sender_req_id) is not None
                )
            if session is None and not fenced:
                refused = retired or retry_of_live_session or pre_cancelled or sleep_fenced
                if (
                    expired_publication
                    and not sleep_fenced
                    and not retired
                    and not retry_of_live_session
                    and not Sender._unclaimed_is_terminal(self, info)
                ):
                    silent_expired = True
                if (sleep_fenced and info.wants_no_submission_result) or (
                    refused and info.sleep_aware and not silent_expired
                ):
                    rejected_publication = True
                if not refused:
                    self._save_peer_req_info(info)
        if received_timestamp is not None:
            with disagg_diagnostics.suppress_diagnostic_errors():
                disagg_diagnostics.emit_event(
                    "ctx_request_data_received",
                    side="ctx",
                    request_id=info.unique_rid,
                    request_id_scope=(
                        disagg_diagnostics.get_request_id_scope(session._base_args.params)
                        if session is not None
                        else "unknown"
                    ),
                    rank_info=self._registrar.self_rank_info,
                    slice_id=info.slice_id,
                    peer_rank=info.instance_rank,
                    peer_instance=info.instance_name,
                    timestamp=received_timestamp,
                )
        if fenced or rejected_publication:
            if rejected_publication:
                # This receiver publication never entered the dispatch table.
                # Echo its token so it cannot settle any earlier publication.
                terminal_no_sub = (
                    not expired_publication
                    or sleep_fenced
                    or Sender._unclaimed_is_terminal(self, info)
                    or session is not None
                    or retired
                    or retry_of_live_session
                )
                self._send_no_submission(info, terminal=terminal_no_sub)
                return
            self._queue_session_quiescence(info.unique_rid, info.instance_name, info.instance_rank)
            return
        if session is None:
            if refused and not silent_expired:
                # Nothing will ever be sent for this request; say so instead of leaving
                # the peer's receive (and its KV pages) waiting forever. Typically the
                # context side timed out waiting for it while the peer's request sat in
                # its generation queue, or it is a retry of a request still in flight.
                reason = (
                    "is fenced for sleep"
                    if sleep_fenced
                    else "has an expired publication fence"
                    if expired_publication
                    else "was cancelled"
                    if pre_cancelled
                    else ("already retired" if retired else "serves an earlier attempt")
                )
                logger.warning(
                    f"_respond_with_kv: TxSession {info.sender_req_id} "
                    f"{reason}; "
                    f"failing REQUEST_DATA for peer rid={info.unique_rid} "
                    f"rank={info.instance_rank}"
                )
                include_aux = Sender._failure_includes_aux(info)
                if sleep_fenced or expired_publication:
                    self._send_failed_result_to_receiver(
                        info, include_aux=include_aux, defer_to_worker=True
                    )
                else:
                    self._send_failed_result_to_receiver(info, include_aux=include_aux)
            return
        with session.lock:
            with self._sessions_lock:
                if self._get_session(info.unique_rid) is not session or session._closed:
                    tasks = None
                    terminal = True
                    include_aux = bool(session._claim_unsubmitted_aux_failures_locked((info,)))
                else:
                    self._save_peer_req_info(info)
                    tasks = list(session.kv_tasks)
                    terminal = session.has_failed()
                    include_aux = False
                    if terminal and info.wants_no_submission_result:
                        if info.instance_rank in session._kv_settled_peer_ranks:
                            # The peer is fenced, so this publication is never written.
                            settled = bool(session._claim_unsubmitted_aux_failures_locked((info,)))
                        else:
                            settled = session._settle_unsubmitted_peer_locked(info.instance_rank)
                        if settled is None:
                            # An in-flight write to this peer reports for it.
                            terminal = False
                            tasks = []
                        include_aux = bool(settled)
                    elif terminal:
                        include_aux = bool(session._claim_unsubmitted_aux_failures_locked((info,)))
            if tasks is None or terminal:
                self._send_failed_result_to_receiver(
                    info, include_aux=session._claim_mismatched_aux_locked(info, include_aux)
                )
                return
        # The executor may retire the session before these dispatches, so the
        # refusal uses the session captured with the tasks.
        for task in tasks:
            self._dispatch_task_to_peer(task, info, session)

    def _send_failed_result_to_receiver(
        self,
        info: RecvReqInfo,
        *,
        include_aux: bool = False,
        defer_to_worker: bool = False,
    ):
        try:
            endpoint = self._get_result_receiver_endpoint(info)
            slice_id = info.slice_id if info.slice_id is not None else 0
            messages = [
                _make_kv_result_msg(
                    self._instance_rank,
                    info.unique_rid,
                    slice_id,
                    True,  # is_last_slice
                    (
                        AgentResult.NOT_SUBMITTED
                        if getattr(info, "wants_no_submission_result", False)
                        else AgentResult.FAILED
                    ),
                    kv_result_report_token=info.kv_result_report_token,
                )
            ]
            if include_aux:
                messages.append(
                    _make_aux_result_msg(
                        self._instance_rank,
                        info.unique_rid,
                        AgentResult.FAILED,
                        kv_result_report_token=info.kv_result_report_token,
                    )
                )
            self._route_result_messages_to_receiver(
                info,
                endpoint,
                messages,
                defer_to_worker=defer_to_worker,
            )
        except Exception as e:
            logger.warning(
                f"_respond_with_kv: failed to abort receiver for rid={info.unique_rid}: {e}"
            )

    def _send_aux_result_to_receiver(
        self,
        info: RecvReqInfo,
        result: AgentResult,
        *,
        defer_to_worker: bool = True,
    ) -> None:
        try:
            endpoint = self._get_result_receiver_endpoint(info)
            message = _make_aux_result_msg(
                self._instance_rank,
                info.unique_rid,
                result,
                kv_result_report_token=info.kv_result_report_token,
            )
            self._route_result_messages_to_receiver(
                info,
                endpoint,
                [message],
                defer_to_worker=defer_to_worker,
            )
        except Exception as error:
            logger.warning(
                f"failed to report auxiliary transfer result for rid={info.unique_rid}: {error}"
            )

    def _send_failed_task_result_to_receiver(self, task: SendTaskBase, info: RecvReqInfo) -> None:
        if not task.is_done:
            task.fail(RuntimeError("transfer rejected before backend submission"))
        try:
            endpoint = self._get_result_receiver_endpoint(info)
            if isinstance(task, KVSendTask):
                result = AgentResult.FAILED
                if getattr(info, "wants_no_submission_result", False):
                    with self._sessions_lock:
                        session = self._get_session(info.unique_rid)
                    if isinstance(session, TxSession):
                        # A peer with a write in flight reports after that write.
                        aux_failure = session._settle_unsubmitted_peer(info.instance_rank)
                        if aux_failure is None:
                            return
                        self._remember_bounce_settlement(info)
                        if aux_failure:
                            self._send_aux_result_to_receiver(info, AgentResult.FAILED)
                    result = AgentResult.NOT_SUBMITTED
                receiver_slice_id = info.slice_id if info.slice_id is not None else 0
                message = _make_kv_result_msg(
                    self._instance_rank,
                    info.unique_rid,
                    receiver_slice_id,
                    True,
                    result,
                    kv_result_report_token=info.kv_result_report_token,
                )
            else:
                with self._sessions_lock:
                    session = self._get_session(info.unique_rid)
                if session is not None:
                    if not session._enforce_physical_ownership:
                        if not session._claim_unsubmitted_aux_failure(info):
                            return
                    elif not session._claim_aux_terminal_result(info.instance_rank):
                        return
                message = _make_aux_result_msg(
                    self._instance_rank,
                    info.unique_rid,
                    AgentResult.FAILED,
                    kv_result_report_token=info.kv_result_report_token,
                )
            self._route_result_messages_to_receiver(
                info,
                endpoint,
                [message],
                defer_to_worker=True,
            )
        except Exception as error:
            logger.warning(f"failed to settle rejected transfer {info.unique_rid}: {error}")

    def _get_result_receiver_endpoint(self, info: RecvReqInfo) -> Optional[str]:
        return self._registrar.get_peer_rank_info(
            info.instance_name, info.instance_rank
        ).self_endpoint

    def _route_result_messages_to_receiver(
        self,
        info: RecvReqInfo,
        endpoint: Optional[str],
        messages: list[list[bytes]],
        *,
        defer_to_worker: bool,
    ) -> None:
        if getattr(info, "wants_no_submission_result", False):
            for message in messages:
                if message[0] == MessageType.AUX_AGENT_RESULT:
                    self._save_bounce_result(
                        info.unique_rid,
                        info.instance_rank,
                        info.kv_result_report_token,
                        info.sleep_aware,
                        message,
                    )
        if defer_to_worker or self.ownership_enabled(info.context_first):
            # Listener-side rejection must share the worker's ordered stream;
            # it cannot overtake an ambiguous write's pending IN_DOUBT report.
            thread_idx = hash((info.unique_rid, info.instance_rank)) % self._num_threads
            for message in messages:
                self._send_task_queues[thread_idx].put((endpoint, message))
            return
        dealer = self._get_or_connect_dealer(endpoint)
        for message in messages:
            dealer.send(message)

    def _get_or_connect_dealer(self, endpoint: Optional[str]):
        if endpoint is None:
            raise ValueError("Sender: peer endpoint is None; peer may not have registered yet")
        if endpoint not in self._dealers:
            self._dealers[endpoint] = ZMQMessenger(mode="DEALER", endpoint=endpoint)
        return self._dealers[endpoint]

    def _save_peer_req_info(self, peer_transfer_req_info: RecvReqInfo):
        req_info = peer_transfer_req_info
        self._add_req_info(req_info.unique_rid, req_info.instance_rank, req_info)
        peer_ri = self._registrar.get_peer_rank_info(req_info.instance_name, req_info.instance_rank)
        expected_transfers = len(self._registrar.get_peer_overlap(peer_ri, peer_ri.dp_rank).ranks)
        if self._is_req_ready(req_info.unique_rid, expected_transfers):
            session = self._get_session(req_info.unique_rid)
            if session is not None and not session.receiver_ready:
                # Time before flag, as in setup_session.
                session.peer_ready_time = time.monotonic()
                session.receiver_ready = True

    def has_all_peer_req_infos(self, unique_rid: int) -> bool:
        req_info = self._get_first_req_info(unique_rid)
        if req_info:
            return self._has_all_peer_req_infos(req_info)
        return False

    def _has_all_peer_req_infos(self, req_info: RecvReqInfo) -> bool:
        peer_ri = self._registrar.get_peer_rank_info(req_info.instance_name, req_info.instance_rank)
        expected_transfers = len(self._registrar.get_peer_overlap(peer_ri, peer_ri.dp_rank).ranks)
        return self._is_req_ready(req_info.unique_rid, expected_transfers)

    def clear_session(self, unique_rid: int):
        with self._sessions_lock:
            if unique_rid in self._sessions:
                del self._sessions[unique_rid]
                # Re-insert so the dict stays ordered by clear time.
                self._retired_rids.pop(unique_rid, None)
                retired_at = time.monotonic()
                with self._peer_requests_lock:
                    ranks = self._peer_requests.pop(unique_rid, None)
                    self._peer_requests_timestamps.pop(unique_rid, None)
                    if not ranks:
                        retired = retired_at
                    elif max(ranks) - min(ranks) < 64:
                        base = min(ranks)
                        retired = (retired_at, base, sum(1 << (rank - base) for rank in ranks))
                    else:
                        retired = (retired_at, frozenset(ranks))
                self._retired_rids[unique_rid] = retired
                return
        self._remove_req_info(unique_rid)

    def _has_peer_publication_locked(self, unique_rid: int, rank: int) -> bool:
        retired = self._retired_rids.get(unique_rid)
        if retired is None:
            with self._peer_requests_lock:
                return rank in self._peer_requests.get(unique_rid, ())
        if not isinstance(retired, tuple):
            return False
        if len(retired) == 3:
            _, base, mask = retired
            return 0 <= rank - base < 64 and bool(mask & (1 << (rank - base)))
        return rank in retired[1]

    def send_cancel_to_receivers(self, unique_rid: int, *, failure: bool = False) -> None:
        """Cancel peer receives, retaining their writers when failure precedes retirement."""
        # Snapshot under the lock to avoid RuntimeError if the listener thread
        # mutates the dict via _add_req_info() concurrently.
        with self._peer_requests_lock:
            req_info_map = self._peer_requests.get(unique_rid)
            req_infos = list(req_info_map.values()) if req_info_map else []
        for req_info in req_infos:
            try:
                peer_ri = self._registrar.get_peer_rank_info(
                    req_info.instance_name, req_info.instance_rank
                )
                message = [MessageType.CANCEL_SESSION, str(unique_rid).encode("ascii")]
                if failure:
                    message.append(b"FAILED")
                self._get_or_connect_dealer(peer_ri.self_endpoint).send(message)
            except Exception as e:
                logger.warning(f"send_cancel_to_receivers: failed for rid={unique_rid}: {e}")

    def shutdown(self):
        watchdog = getattr(self, "_retirement_watchdog", None)
        if watchdog is not None:
            watchdog.request_shutdown()
            watchdog.require_retired()
        with self._sessions_lock:
            if self._shutdown:
                return
            if any(
                (session := self._get_session(rid)) is not None
                and session._enforce_physical_ownership
                for rid in self._sessions
            ):
                raise RuntimeError("Sender refuses shutdown while transfer ownership is active")
            if any(self._pending_settlements):
                raise RuntimeError("Sender refuses shutdown while settlement reports are pending")
            self._shutdown_requested = True

        self._messenger.stop()
        with self._sessions_lock:
            self._quiescence_closed = True

        for q in self._send_task_queues:
            q.put(None)
        for t in self._worker_threads:
            t.join(timeout=5)
        if self._fabric is not None:
            self._fabric.shutdown()
            # A worker still inside a fabric job at the join above may, once the writer drained,
            # fall back to the transfer agent: such a worker must finish before the agents are
            # invalidated and the registrations released, and one that does not fail-stops. Any
            # other live worker (one blocked in an ordinary transfer-agent write) is left
            # behind, as without the writer.
            fabric_threads = self._fabric_job_threads

            def in_fabric_job(t: threading.Thread) -> bool:
                return t.is_alive() and t.ident in fabric_threads

            deadline = time.monotonic() + _SENDER_FABRIC_WORKER_DRAIN_S
            while any(in_fabric_job(t) for t in self._worker_threads):
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                for t in self._worker_threads:
                    if in_fabric_job(t):
                        t.join(timeout=min(left, 0.05))
            stuck = [t.name for t in self._worker_threads if in_fabric_job(t)]
            if stuck:
                fabric_writer.fail_stop(
                    f"sender workers {stuck} still in a fabric job after the fabric writer drained"
                )

        # Snapshot under lock as defense in depth.
        with self._loaded_remote_agents_lock:
            loaded_agents = list(self._loaded_remote_agents)
            self._loaded_remote_agents.clear()
        # Invalidate all loaded remote agents to release fabric/POSIX FD resources.
        for agent_name in loaded_agents:
            try:
                self._agent.invalidate_remote_agent(agent_name)
            except Exception as e:
                logger.warning(
                    f"Failed to invalidate remote agent '{agent_name}' during shutdown: {e}"
                )
        for dealer in self._dealers.values():
            try:
                dealer.stop()
            except Exception as e:
                logger.warning(f"Failed to stop dealer during Sender shutdown: {e}")
        self._dealers.clear()
        self._shutdown = True

    def __del__(self):
        try:
            self.shutdown()
        except Exception as e:
            logger.warning(f"Sender.__del__: exception during shutdown: {e}")

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb):
        self.shutdown()


class TxSession(TxSessionBase):
    cancelled_by_peer: bool = False
    """Only meaningful once the session is CANCELLED."""

    _failure_cancel_notified: bool

    _routed_cancelled: bool = False

    def __init__(
        self,
        request_id: int,
        params: DisaggregatedParams,
        sender: Sender,
        aux_buffer: Optional[AuxBuffer] = None,
        timeout_s: Optional[float] = None,
        prompt_len: Optional[int] = None,
        overall_timeout_s: Optional[float] = None,
        *,
        retirement_watchdog: Optional[RetirementWatchdog] = None,
        prompt_embeds_digest: Optional[bytes],
    ):
        super().__init__(sender, SessionArgsBase(params, prompt_len=prompt_len))
        self._timeout_s = timeout_s
        self._overall_timeout_s = overall_timeout_s
        # Compared with every generation_first REQUEST_DATA before any write to it.
        self._prompt_embeds_digest = prompt_embeds_digest
        self._refused_peer_ranks: set[int] = set()
        # Packed first-token logprobs that every auxiliary SUCCESS carries.
        self._first_gen_log_probs: Optional[bytes] = None
        self._deadline_monotonic_s: Optional[float] = None
        self._need_aux = params.schedule_style == DisaggScheduleStyle.GENERATION_FIRST
        self._enforce_physical_ownership = Sender.ownership_enabled(
            sender, params.schedule_style == DisaggScheduleStyle.CONTEXT_FIRST
        )
        self._sender: Sender  # narrow base class type for Pylance
        self._agent_generation: Optional[int] = None
        self.request_id = request_id
        self._retirement = None
        if retirement_watchdog is not None and self._enforce_physical_ownership:
            if overall_timeout_s is None:
                raise ValueError("deadline retirement requires the overall transfer timeout")
            self._retirement = retirement_watchdog.create_owner(
                request_id, "send", overall_timeout_s
            )
        self._aux_buffer = aux_buffer
        self.aux_slot = None
        try:
            if aux_buffer is not None:
                self.aux_slot = aux_buffer.alloc_slot().id
        except Exception:
            if self._retirement is not None:
                self._retirement.close()
            raise
        self.receiver_ready: bool = False
        # time.monotonic() when receiver_ready turned True, i.e. every peer rank had asked.
        self.peer_ready_time: Optional[float] = None
        self.kv_tasks = []
        self.aux_task = None
        self._reported_aux_peer_ranks: set[int] = set()
        self._direct_aux_started_peer_ranks: set[int] = set()
        # Peers with an admitted KV write that has not reported yet. Added under
        # ``lock`` at the admission check that cancellation fences. One worker
        # serves each peer in order, so a peer outside this set has no write in
        # flight and every earlier write already reported its outcome.
        self._kv_writing_peer_ranks: set[int] = set()
        # Bounce peers whose destination already has its terminal KV result from
        # this session. Admission refuses any later KV write to them.
        self._kv_settled_peer_ranks: set[int] = set()
        # Peers whose failed auxiliary write still awaits remote scatter drain.
        self._aux_held_peer_ranks: set[int] = set()
        # Publications captured at retirement, which unregisters them from Sender.
        self._retired_publications: dict[int, RecvReqInfo] = {}
        self._has_last_slice = False
        self.lock = threading.Lock()
        self._logical_outcomes = _LogicalOutcomes(self._retirement)

        self._exception: Optional[Exception] = None
        self._closed = False
        self._terminal_status: Optional[SessionStatus] = None
        self.transfer_start_time = None
        self.transfer_end_time = None
        # Must be last: makes session visible to listener thread,
        # so all attributes above must be initialized first.
        try:
            self._sender.setup_session(self)
        except Exception:
            with self._sender._sessions_lock:
                entry = self._sender._sessions.get(self.disagg_request_id)
                if entry is self or (isinstance(entry, weakref.ReferenceType) and entry() is self):
                    self._sender._sessions.pop(self.disagg_request_id, None)
            if self._retirement is not None:
                self._retirement.close()
            if self._aux_buffer is not None and self.aux_slot is not None:
                self._aux_buffer.free_slot(self.aux_slot)
                self.aux_slot = None
            self._closed = True
            raise

    @property
    def disagg_request_id(self) -> int:
        return get_wire_request_id(self._base_args.params, self.request_id)

    @property
    def status(self) -> SessionStatus:
        if getattr(self, "_retirement", None) is not None:
            terminal = self._logical_outcomes.terminal
            if terminal is not None:
                return terminal.status
        if self._terminal_status is not None:
            return self._terminal_status
        # A chunk may fail before the final task is created.
        if self._exception is not None or any(t.status == TaskStatus.ERROR for t in self.kv_tasks):
            return SessionStatus.ERROR
        kv_all_transferred = (
            self._has_last_slice
            and bool(self.kv_tasks)
            and all(t.status == TaskStatus.TRANSFERRED for t in self.kv_tasks)
        )
        aux_done = not self._need_aux or (
            self.aux_task is not None and self.aux_task.status == TaskStatus.TRANSFERRED
        )
        if kv_all_transferred and aux_done:
            retirement = getattr(self, "_retirement", None)
            if retirement is not None and not retirement.is_complete:
                return SessionStatus.TRANSFERRING
            return SessionStatus.TRANSFERRED
        if kv_all_transferred or (
            self.kv_tasks and any(t.status == TaskStatus.TRANSFERRING for t in self.kv_tasks)
        ):
            return SessionStatus.TRANSFERRING
        return SessionStatus.READY if self.receiver_ready else SessionStatus.INIT

    def _timeout_progress_description(self) -> str:
        """Describe observed send progress without advancing state or waiting.

        Counts cover per-peer KV and AUX operations, not requests. They can
        contain several phases at once and are not an all-receiver readiness
        barrier or a snapshot of the earlier deadline-expiry instant.

        Returns:
            Best-effort local progress, with unavailable evidence explicit.
        """
        if not self.lock.acquire(blocking=False):
            return "progress_at_observation=unavailable(session_busy)"
        try:
            tasks = list(self.kv_tasks)
            source_pieces = len(tasks)
            receiver_ready_seen = self.receiver_ready
            if self.aux_task is not None:
                tasks.append(self.aux_task)
        finally:
            self.lock.release()
        prefix = (
            f"progress_at_observation=tx source_pieces={source_pieces} "
            f"receiver_readiness_seen={receiver_ready_seen}"
        )
        if not self._enforce_physical_ownership:
            return f"{prefix} operation_phases=unavailable(ownership_disabled)"
        counts = dict.fromkeys(_PhysicalOperationState, 0)
        busy_tasks = 0
        for task in tasks:
            states = task._physical_owner.try_snapshot_operation_states()
            if states is None:
                busy_tasks += 1
                continue
            for state in states:
                counts[state] += 1
        phases = ",".join(
            f"{'pre_submission' if state is _PhysicalOperationState.ADMITTED else state.value.lower()}={count}"
            for state, count in counts.items()
        )
        return f"{prefix} operation_phases=[{phases}] unavailable_tasks={busy_tasks}"

    def _emit_deadline_event(self, event: str, timer_start_s: float | None = None) -> None:
        """Observe the native wait deadline without changing its policy.

        Args:
            event: Deadline-creation or expiry-observation event name.
            timer_start_s: Existing monotonic clock reading that anchored the deadline.
        """
        with disagg_diagnostics.suppress_diagnostic_errors():
            deadline = self._deadline_monotonic_s
            if deadline is None:
                return
            timeout_s = self._overall_timeout_s
            if timeout_s is None or timeout_s <= 0:
                timeout_s = _FALLBACK_TX_OVERALL_TIMEOUT_S
            disagg_diagnostics.emit_event(
                event,
                side="ctx",
                request_id=self.disagg_request_id,
                request_id_scope=disagg_diagnostics.get_request_id_scope(self._base_args.params),
                local_request_id=self.request_id,
                rank_info=self._sender._registrar.self_rank_info,
                timeout_owner="native_tx_session",
                timer_start_monotonic_ns=(
                    int(timer_start_s * 1_000_000_000) if timer_start_s is not None else None
                ),
                deadline_monotonic_ns=int(deadline * 1_000_000_000),
                timeout_ms=timeout_s * 1000,
            )

    def send(self, chunk: Chunk) -> None:
        if self.transfer_start_time is None:
            self.transfer_start_time = tensorrt_llm.bindings.global_steady_clock_now()
        with self.lock:
            if self._retirement is not None and self._has_last_slice:
                raise RuntimeError("cannot send another KV piece after the final slice")
            if not self.kv_tasks:
                overall_timeout_s = self._overall_timeout_s
                if overall_timeout_s is None or overall_timeout_s <= 0:
                    overall_timeout_s = _FALLBACK_TX_OVERALL_TIMEOUT_S
                timeout_start = time.monotonic()
                self._deadline_monotonic_s = timeout_start + overall_timeout_s
                if disagg_diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
                    self._emit_deadline_event("ctx_native_deadline_started", timeout_start)
            params = self._base_args.params
            slice_id = len(self.kv_tasks)
            task = KVSendTask(
                chunk,
                params,
                slice_id,
                prompt_len=self._base_args.prompt_len,
            )
            task._unique_rid = self.disagg_request_id
            task._enforce_physical_ownership = self._enforce_physical_ownership
            task.bind_logical_outcomes(self._logical_outcomes)
            self.kv_tasks.append(task)
            self._has_last_slice |= chunk.is_last
            if self._retirement is not None and self._has_last_slice:
                if not self._need_aux or self.aux_task is not None:
                    self._logical_outcomes.seal()
            req_info_snapshot = dict(self._sender._get_req_info(task._unique_rid) or {})
        self._sender.dispatch_task(task, req_info_snapshot)

    def send_aux(self) -> AuxSendTask:
        aux_failures: list[RecvReqInfo] = []
        terminal_error: Optional[Exception] = None
        task: Optional[AuxSendTask] = None
        with self.lock:
            if self._retirement is not None and self.aux_task is not None:
                return self.aux_task
            # In the ownership bridge's generation-first no-retry profile,
            # prefill waits for every REQUEST_DATA, so this peer snapshot is sealed.
            req_info_snapshot = dict(self._sender._get_req_info(self.disagg_request_id) or {})
            if self._closed or self._terminal_status is not None:
                terminal_error = self._exception or RuntimeError(
                    f"TxSession {self.disagg_request_id} became terminal before auxiliary submission"
                )
                aux_failures = self._claim_unsubmitted_aux_failures_locked(
                    req_info_snapshot.values()
                )
            else:
                params = self._base_args.params
                task = AuxSendTask(params, self.aux_slot)
                task._unique_rid = self.disagg_request_id
                task._enforce_physical_ownership = self._enforce_physical_ownership
                task.bind_logical_outcomes(self._logical_outcomes)
                self.aux_task = task
                if self._retirement is not None and self._has_last_slice:
                    self._logical_outcomes.seal()
        self._report_unsubmitted_aux_failures(aux_failures)
        if terminal_error is not None:
            raise terminal_error
        assert task is not None
        self._sender.dispatch_task(task, req_info_snapshot)
        return task

    def _claim_unsubmitted_aux_failures_locked(
        self, req_infos: Iterable[RecvReqInfo]
    ) -> list[RecvReqInfo]:
        if not self._need_aux:
            return []
        claimed = []
        for info in req_infos:
            peer_rank = info.instance_rank
            if self._enforce_physical_ownership:
                started = (
                    self.aux_task is not None
                    and self.aux_task.has_started_physical_operation(peer_rank)
                )
            else:
                started = peer_rank in self._direct_aux_started_peer_ranks
            if started:
                continue
            if not self._claim_aux_terminal_result_locked(peer_rank):
                continue
            claimed.append(info)
        return claimed

    def _claim_aux_terminal_result_locked(self, peer_rank: int) -> bool:
        """Claim the only terminal AUX result report permitted for one peer.

        Terminal cleanup and worker completion both use this claim. Exactly one
        path may publish terminal evidence so the receiver never sees
        contradictory results for the same operation. The caller must hold
        ``lock``.
        """
        if peer_rank in self._reported_aux_peer_ranks:
            return False
        self._reported_aux_peer_ranks.add(peer_rank)
        return True

    def _claim_aux_terminal_result(self, peer_rank: int) -> bool:
        with self.lock:
            return self._claim_aux_terminal_result_locked(peer_rank)

    def _claim_unsubmitted_aux_failure(self, info: RecvReqInfo) -> bool:
        with self.lock:
            return bool(self._claim_unsubmitted_aux_failures_locked((info,)))

    def _claim_mismatched_aux_locked(
        self, info: RecvReqInfo, include_aux: Optional[bool]
    ) -> Optional[bool]:
        """Add the auxiliary failure a refused generation_first receiver of this sender waits for.

        A context_first sender writes no auxiliary result, so its claims never
        include one. The caller holds ``lock`` and passes the claim it made for
        ``info``. The function keeps None, which means an in-flight write reports instead.

        Returns:
            Whether the failure report must carry an auxiliary failure.
        """
        if include_aux is False and not self._need_aux and not info.context_first:
            return self._claim_aux_terminal_result_locked(info.instance_rank)
        return include_aux

    def _claim_unwritten_peer_failure_locked(self, info: RecvReqInfo) -> Optional[bool]:
        """Claim the terminal failure report for a publication no write was dispatched to.

        The caller holds ``lock``. Returns None when an in-flight write to the
        peer reports for it instead, otherwise whether the report must also
        carry an auxiliary failure.
        """
        if not info.wants_no_submission_result:
            return bool(self._claim_unsubmitted_aux_failures_locked((info,)))
        if info.instance_rank in self._kv_settled_peer_ranks:
            # The peer is fenced, so this publication is never written.
            return bool(self._claim_unsubmitted_aux_failures_locked((info,)))
        return self._settle_unsubmitted_peer_locked(info.instance_rank)

    def _report_unsubmitted_aux_failures(self, req_infos: list[RecvReqInfo]) -> None:
        for info in req_infos:
            self._sender._send_aux_result_to_receiver(info, AgentResult.FAILED)

    def pack_aux(self, request: LlmRequest) -> None:
        """Fill the aux buffer slot with token data from the given request."""
        assert self._aux_buffer is not None, "No aux_buffer set for this session"
        assert self.aux_slot is not None, "No aux_slot set for this session"
        self._aux_buffer.fill_slot(self.aux_slot, request)
        self._first_gen_log_probs = _pack_first_gen_log_probs(request)

    def is_completed(self) -> bool:
        """Non-blocking check: has the transfer completed successfully?"""
        return self.status is SessionStatus.TRANSFERRED and (
            not getattr(self, "_enforce_physical_ownership", False) or self.resources_drained()
        )

    @property
    def timed_out(self) -> bool:
        """Whether the whole-session deadline committed the terminal outcome."""
        terminal = self._logical_outcomes.terminal
        return terminal is not None and terminal.timed_out

    @property
    def committed_failure(self) -> bool:
        """Whether a failure, including a timeout, committed before any cancellation.

        Unlike ``status``, a later cancellation does not hide it, and reading it
        polls neither the session nor its deadline.
        """
        return self._logical_outcomes.failed

    def has_failed(self) -> bool:
        """Non-blocking check: has the transfer failed or been cancelled?"""
        if self.status in (SessionStatus.ERROR, SessionStatus.CANCELLED):
            return True
        if any(task.status == TaskStatus.ERROR for task in self.kv_tasks):
            return True
        return self.aux_task is not None and self.aux_task.status == TaskStatus.ERROR

    def resources_drained(self) -> bool:
        if not getattr(self, "_enforce_physical_ownership", False):
            tasks = self.kv_tasks + ([self.aux_task] if self.aux_task is not None else [])
            if any(getattr(task, "_native_inflight", 0) > 0 for task in tasks):
                return False
            if self._routed_cancelled:
                return True
            return not any(task.status == TaskStatus.TRANSFERRING for task in tasks)
        retirement = getattr(self, "_retirement", None)
        if retirement is not None and not retirement.can_retire():
            return False
        tasks = self.kv_tasks + ([self.aux_task] if self.aux_task is not None else [])
        return all(task.resources_drained for task in tasks)

    def _close_requires_drain(self) -> bool:
        return (
            getattr(self, "_enforce_physical_ownership", False)
            or self._routed_cancelled
            or getattr(getattr(self, "_sender", None), "_recover_agent", None) is not None
            # A bounce-capable sender can still issue direct writes to a peer.
            or any(getattr(task, "_native_inflight", 0) for task in self.kv_tasks)
            or bool(getattr(self.aux_task, "_native_inflight", 0))
        )

    def _failed_wait_result(self) -> Optional[WaitResult]:
        if self._close_requires_drain() and not self.resources_drained():
            return None
        return WaitResult.FAILED

    def _completed_wait_result(self) -> Optional[WaitResult]:
        if getattr(self, "_retirement", None) is not None and not self.is_completed():
            return None
        return WaitResult.COMPLETED

    def cancel(self, by_peer: bool = False) -> bool:
        """Cancel the session and notify the remote receiver. ``True`` if the ask went out.

        Safe to call multiple times. TRANSFERRING tasks keep running (mid-write).
        Only INIT tasks have their events signalled immediately.
        The lock serializes with _deliver_kv_to_agent() so has_transferring_tasks()
        is accurate the moment this returns.
        """
        if not self.cancel_local(by_peer=by_peer):
            return False
        self._sender.send_cancel_to_receivers(self.disagg_request_id)
        return True

    def cancel_local(
        self, by_peer: bool = False, *, report_unsubmitted_aux: bool = True, routed: bool = False
    ) -> bool:
        aux_failures: list[RecvReqInfo] = []
        retirement = getattr(self, "_retirement", None)
        if retirement is not None:
            retirement.request_drain("peer cancellation" if by_peer else "cancellation")
        with self.lock:
            self._routed_cancelled = getattr(self, "_routed_cancelled", False) or routed
            # A later cancellation must still notify peers after logical failure.
            # The logical arbiter preserves whichever outcome already committed.
            if self._terminal_status == SessionStatus.CANCELLED:
                return False
            self._logical_outcomes.cancel(by_peer)
            self._terminal_status = SessionStatus.CANCELLED
            if self._enforce_physical_ownership and not self._need_aux:
                # The context may retire before GEN arrives. Preserve a fence
                # so late REQUEST_DATA cannot recreate a writer for this ID.
                with self._sender._sessions_lock:
                    self._sender._pre_cancelled_rids.setdefault(self.disagg_request_id, by_peer)
            # Who asked is not recoverable later, and the two differ: the peer asking is a transfer
            # error, our own side asking is an ordinary end.
            self.cancelled_by_peer = by_peer
            exc = RuntimeError(f"TxSession {self.disagg_request_id} cancelled")
            direct_recovery = (
                not self._enforce_physical_ownership
                and getattr(self._sender, "_recover_agent", None) is not None
            )
            for task in self.kv_tasks:
                if task.status == TaskStatus.INIT or direct_recovery or routed:
                    task.fail(exc)
            if self.aux_task is not None and (
                self.aux_task.status == TaskStatus.INIT or direct_recovery or routed
            ):
                self.aux_task.fail(exc)
            req_infos = list((self._sender._get_req_info(self.disagg_request_id) or {}).values())
            no_kv_submitted = not self._enforce_physical_ownership and not self.kv_tasks
            unsubmitted_kv: list[RecvReqInfo] = []
            if report_unsubmitted_aux:
                aux_failures = self._claim_unsubmitted_aux_failures_locked(req_infos)
            if report_unsubmitted_aux and not self._enforce_physical_ownership:
                # Settling an idle bounce peer under this lock fences its later
                # writes; a writing peer reports once its write finishes.
                for info in req_infos:
                    if not getattr(info, "wants_no_submission_result", False):
                        continue
                    aux_failure = self._settle_unsubmitted_peer_locked(info.instance_rank)
                    if aux_failure is not None:
                        unsubmitted_kv.append(info)
                        if aux_failure:
                            aux_failures.append(info)
        self._report_unsubmitted_aux_failures(aux_failures)
        for info in unsubmitted_kv:
            self._sender._send_no_submission(info)
        if no_kv_submitted and report_unsubmitted_aux and not self._routed_cancelled:
            for info in req_infos:
                if not getattr(info, "wants_no_submission_result", False):
                    self._sender._send_failed_result_to_receiver(info, defer_to_worker=True)
        return True

    def _settle_unsubmitted_peer_locked(self, peer_rank: int) -> Optional[bool]:
        """Claim the terminal no-submission report for an idle bounce peer.

        The caller holds ``lock``. A receiver stops waiting for the auxiliary
        result of a writer that reports no KV submission, so the peer's
        unstarted auxiliary write is claimed here as well.

        Returns:
            None when the peer cannot be settled now: a KV or auxiliary write to
            it is in flight (that write reports), or it was already settled.
            Otherwise whether the caller must also report an auxiliary failure.
        """
        aux_in_flight = peer_rank in self._aux_held_peer_ranks or (
            peer_rank in self._direct_aux_started_peer_ranks
            and peer_rank not in self._reported_aux_peer_ranks
        )
        if (
            aux_in_flight
            or peer_rank in self._kv_writing_peer_ranks
            or peer_rank in self._kv_settled_peer_ranks
        ):
            return None
        self._kv_settled_peer_ranks.add(peer_rank)
        return (
            self._need_aux
            and peer_rank not in self._direct_aux_started_peer_ranks
            and self._claim_aux_terminal_result_locked(peer_rank)
        )

    def _settle_unsubmitted_peer(self, peer_rank: int) -> Optional[bool]:
        with self.lock:
            return self._settle_unsubmitted_peer_locked(peer_rank)

    def _finish_kv_write(self, peer_rank: int, *, final: bool, bounce: bool) -> Optional[bool]:
        """Retire a peer's admitted KV write after its result was sent.

        Returns None unless the worker must report that no further KV write
        reaches a bounce peer: the write was not the peer's last and this
        session will not send more. Otherwise whether an auxiliary failure must
        be reported too.
        """
        with self.lock:
            self._kv_writing_peer_ranks.discard(peer_rank)
            if not bounce:
                return None
            if final:
                self._kv_settled_peer_ranks.add(peer_rank)
                return None
            if not (self._routed_cancelled or self.has_failed()):
                return None
            return self._settle_unsubmitted_peer_locked(peer_rank)

    def has_transferring_tasks(self) -> bool:
        """True if any KV or auxiliary task is currently mid-write.

        cancel_request() must return False while this is True.
        """
        with self.lock:
            return not self.resources_drained()

    def wait_complete(self, blocking: bool = True) -> Optional[WaitResult]:
        """Poll or block until KV (and optionally aux) transfer finishes.

        With blocking=True (default): retries bounded wait slices until the
        transfer finishes or its overall deadline expires. Deadline expiry is
        nonterminal: callers must retain the session and its KV pages because
        peer writes may still be active. Errors and cancellation remain
        terminal, but likewise do not prove that peer writes quiesced.
        With blocking=False: polls non-blockingly; returns None if any KV task
        or aux is not yet done.
        """
        if self.has_failed():
            return self._failed_wait_result()
        if not self.kv_tasks:
            return None
        if not blocking:
            has_pending = False
            for task in self.kv_tasks:
                if task.status == TaskStatus.ERROR:
                    return self._failed_wait_result()
                if task.status != TaskStatus.TRANSFERRED:
                    has_pending = True
            if has_pending:
                return None
            if self._need_aux:
                if self.aux_task is None:
                    return None
                if self.aux_task.status == TaskStatus.ERROR:
                    return self._failed_wait_result()
                if self.aux_task.status != TaskStatus.TRANSFERRED:
                    return None
            return (
                self._failed_wait_result() if self.has_failed() else self._completed_wait_result()
            )

        # send() normally anchors this once, at the first dispatched KV task.
        # Keep direct/internal TxSession construction bounded as well, and never
        # reset the deadline on a later block-all call.
        if self._deadline_monotonic_s is None:
            overall_timeout_s = self._overall_timeout_s
            if overall_timeout_s is None or overall_timeout_s <= 0:
                overall_timeout_s = _FALLBACK_TX_OVERALL_TIMEOUT_S
            with self.lock:
                if self._deadline_monotonic_s is None:
                    timeout_start = time.monotonic()
                    self._deadline_monotonic_s = timeout_start + overall_timeout_s
                    if disagg_diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
                        self._emit_deadline_event("ctx_native_deadline_started", timeout_start)

        # ``_timeout_s`` bounds one scheduler wait slice. The separate absolute
        # deadline is shared by every KV task and aux; it is never reset by a
        # later wait_complete() call.
        wait_slice_s = self._timeout_s
        if wait_slice_s is None or wait_slice_s <= 0:
            wait_slice_s = _FALLBACK_TX_WAIT_SLICE_S

        def wait_for_task(task: SendTaskBase) -> Optional[WaitResult]:
            while True:
                # A task/session terminal state observed at the deadline
                # boundary takes precedence over TIMEOUT.
                if self.has_failed():
                    return self._failed_wait_result()
                if task.status == TaskStatus.TRANSFERRED:
                    return self._failed_wait_result() if self.has_failed() else WaitResult.COMPLETED

                remaining_s = None
                if self._deadline_monotonic_s is not None:
                    remaining_s = self._deadline_monotonic_s - time.monotonic()
                    if remaining_s <= 0:
                        # The worker can publish terminal state between the
                        # checks above and the clock read. Preserve boundary
                        # precedence before classifying this as a timeout.
                        if self.has_failed():
                            return self._failed_wait_result()
                        if task.status == TaskStatus.TRANSFERRED:
                            return (
                                self._failed_wait_result()
                                if self.has_failed()
                                else WaitResult.COMPLETED
                            )
                        if disagg_diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
                            self._emit_deadline_event("ctx_native_deadline_observed")
                        return WaitResult.TIMEOUT
                timeout_s = wait_slice_s if remaining_s is None else min(wait_slice_s, remaining_s)
                task.wait(timeout=timeout_s)

        # A bounded slice keeps cancellation and sibling failure observable.
        for task in self.kv_tasks:
            result = wait_for_task(task)
            if result != WaitResult.COMPLETED:
                return result
        if self._need_aux:
            if self.aux_task is None:
                # _finalize_send() installs the aux task synchronously before
                # returning from respond_and_send_async(). Once every KV task is
                # terminal, a missing required aux task is an invariant error,
                # not an asynchronously pending transfer.
                with self.lock:
                    if self._terminal_status not in (
                        SessionStatus.ERROR,
                        SessionStatus.CANCELLED,
                    ):
                        self._exception = RuntimeError(
                            "required auxiliary transfer was not dispatched"
                        )
                        self._logical_outcomes.fail(self._exception)
                        self._terminal_status = SessionStatus.ERROR
                return WaitResult.FAILED
            result = wait_for_task(self.aux_task)
            if result != WaitResult.COMPLETED:
                return result
        return (
            self._failed_wait_result()
            if self.status in (SessionStatus.ERROR, SessionStatus.CANCELLED)
            else self._completed_wait_result()
        )

    def set_exception(self, reason: str = "") -> None:
        msg = f"TxSession {self.disagg_request_id} exception"
        if reason:
            msg += f": {reason}"
        aux_failures: list[RecvReqInfo] = []
        with self.lock:
            if self._exception is None:
                self._exception = RuntimeError(msg)
            self._logical_outcomes.fail(self._exception)
            if self._terminal_status is None:
                self._terminal_status = SessionStatus.ERROR
            for task in self.kv_tasks:
                if not task.is_done:
                    task.fail(self._exception)
            if self.aux_task is not None and not self.aux_task.is_done:
                self.aux_task.fail(self._exception)
            req_infos = list((self._sender._get_req_info(self.disagg_request_id) or {}).values())
            aux_failures = self._claim_unsubmitted_aux_failures_locked(req_infos)
        self._report_unsubmitted_aux_failures(aux_failures)

    @property
    def exception(self) -> Optional[Exception]:
        return self._exception

    def close(self) -> bool:
        unsubmitted_kv: list[RecvReqInfo] = []
        aux_failures: list[RecvReqInfo] = []
        with self.lock:
            if self._closed:
                return True
            if self._close_requires_drain() and not self.resources_drained():
                return False
            retirement = getattr(self, "_retirement", None)
            if retirement is not None and not retirement.close():
                return False
            self._closed = True
            get_req_info = getattr(self._sender, "_get_req_info", None)
            if (
                not getattr(self, "_enforce_physical_ownership", False)
                and hasattr(self, "_kv_settled_peer_ranks")
                and get_req_info is not None
            ):
                # Retirement unregisters the session, after which a queued piece
                # can no longer report. Settle every idle bounce peer first.
                self._retired_publications = dict(get_req_info(self.disagg_request_id) or {})
                for info in self._retired_publications.values():
                    if not getattr(info, "wants_no_submission_result", False):
                        continue
                    aux_failure = self._settle_unsubmitted_peer_locked(info.instance_rank)
                    if aux_failure is None:
                        # A settled or in-flight KV write says nothing about an unstarted AUX write.
                        aux_failures.extend(self._claim_unsubmitted_aux_failures_locked((info,)))
                    else:
                        unsubmitted_kv.append(info)
                        if aux_failure:
                            aux_failures.append(info)
        for info in unsubmitted_kv:
            self._sender._send_no_submission(info)
        self._report_unsubmitted_aux_failures(aux_failures)
        if self._aux_buffer is not None and self.aux_slot is not None:
            self._aux_buffer.free_slot(self.aux_slot)
            self.aux_slot = None
        # Unregister from Sender; keep fields alive for in-flight worker threads.
        if self._sender is not None:
            self._sender.clear_session(self.disagg_request_id)
        return True

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc, _tb):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception as e:
            logger.warning(f"TxSession.__del__: exception during close: {e}")


class KVRecvTask(_LogicalTask):
    def __init__(
        self,
        unique_rid: Optional[int],
        chunk: Chunk,
        slice_id: int,
        params: DisaggregatedParams,
        aux_slot: Optional[int],
        expected_write_bytes: Optional[int] = None,
    ):
        super().__init__()
        self._event = threading.Event()
        self.slice_id = slice_id
        self.status = TaskStatus.INIT
        self.expected_transfers = 0
        # One terminal result per writer rank, keyed by the rank the result frame carries.
        self._writer_reports: dict[int, bool] = {}
        self._unsubmitted_writers: set[int] = set()
        self._drained_writers: set[int] = set()
        # Verified-range admission accounting: the receiver-computed byte
        # total the writers must cover for this piece, and the bytes the
        # writers attested as actually submitted-and-completed. None means
        # "unknown" and the task can never become write-verified.
        self.expected_write_bytes = expected_write_bytes
        self.verified_write_bytes = 0

        self._unique_rid = unique_rid
        self._chunk = chunk
        self._params = params
        self._exception: Optional[Exception] = None
        self._aux_slot = aux_slot
        self._perf_timer = PerfTimer() if perf_log_manager.enabled else None
        self._physical_owner: Optional[_ReceiveOperationOwner] = None
        # Per-writer report tokens this receiver published for the task.
        self._kv_result_report_tokens: dict[int, bytes] = {}
        self._writer_routes: list[str] = []
        self._legacy_published = False
        # Sent in this task's REQUEST_DATA; see RecvReqInfo.prompt_embeds_digest.
        self._prompt_embeds_digest: Optional[bytes] = None

    def fail(self, exc: Exception) -> None:
        """Mark the task ERROR.

        Callers hold the owning RxSession.lock, unless that session is already closed and
        unregistered (then no other thread can reach the task).
        """
        self._logical_outcomes.fail(exc)
        self._exception = exc
        self.status = TaskStatus.ERROR
        self._event.set()

    def complete(self) -> None:
        """Mark the task TRANSFERRED unless it already failed.

        Callers hold the owning RxSession.lock, which makes this check-then-set atomic against
        fail(). Status is set before _event, so a thread woken by _event reads the status that
        complete() set.
        """
        if self.status == TaskStatus.ERROR:
            return
        self._logical_outcomes.complete(self._logical_index)
        self.status = TaskStatus.TRANSFERRED
        self._event.set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Block until terminal state. Returns True if done, False on timeout."""
        return self._event.wait(timeout=timeout)

    @property
    def write_verified(self) -> bool:
        """True when every published destination byte has attested write coverage.

        Strict equality: an over-count (more attested bytes than published)
        indicates duplicated or misrouted writes and is as disqualifying as a
        missing write.
        """
        return (
            self.status == TaskStatus.TRANSFERRED
            and self.expected_write_bytes is not None
            and self.verified_write_bytes == self.expected_write_bytes
        )

    @property
    def is_done(self) -> bool:
        return self._event.is_set()

    def note_writer_report(self, peer_rank: int, succeeded: bool) -> tuple[bool, bool]:
        """Record one writer's terminal word: whether this rank had yet to speak, and whether every
        expected writer has now succeeded.

        The first answer is an edge, not a level. A rank keeps the first result it reports, and a
        repeat is refused outright, so the caller settles the piece once rather than once per frame.
        Callers hold ``RxSession.lock``, which serializes the writes.
        """
        # TODO: a report from a rank outside the authorized writer set is counted, not rejected.
        if peer_rank in self._writer_reports:
            previous = self._writer_reports[peer_rank]
            if previous != succeeded:
                logger.warning(
                    f"KV writer {peer_rank} reported success={succeeded} for slice {self.slice_id} "
                    f"after reporting success={previous}; the first result stands"
                )
            return False, False
        self._writer_reports[peer_rank] = succeeded
        all_succeeded = len(self._writer_reports) == self.expected_transfers and all(
            self._writer_reports.values()
        )
        return True, all_succeeded

    @property
    def reports_outstanding(self) -> bool:
        """Whether a writer's terminal word about this task is still missing.

        A logical outcome is not an answer to this: one writer's failure settles the task while
        its siblings write on. The ownership owner tracks its own cohort and answers for itself.
        """
        if self._physical_owner is not None:
            return not self._physical_owner.all_writers_reported
        return len(self._writer_reports) < self.expected_transfers

    def begin_publication(self) -> None:
        if self._physical_owner is None:
            self._physical_owner = _ReceiveOperationOwner(self._retirement)
        self._physical_owner.begin_publication()

    def _get_physical_owner(self) -> _ReceiveOperationOwner:
        if self._physical_owner is None:
            raise RuntimeError("receive operation owner was not initialized")
        return self._physical_owner

    def seal_writer_cohort(self, writer_cohort: Optional[set[int]] = None) -> None:
        self._get_physical_owner().seal_writer_cohort(self.expected_transfers, writer_cohort)

    def finish_publication(self) -> None:
        self._get_physical_owner().finish_publication()

    def abort_publication(self, published_writers: set[int]) -> None:
        self._get_physical_owner().abort_publication(published_writers)

    def cancel_unpublished(self) -> bool:
        return self._get_physical_owner().cancel_unpublished()

    def record_writer_in_doubt(self, peer_rank: int) -> bool:
        return self._get_physical_owner().record_writer_in_doubt(peer_rank)

    def record_writer_settlement(self, peer_rank: int) -> bool:
        return self._get_physical_owner().record_writer_settlement(peer_rank)

    def record_writer_result(self, peer_rank: int, succeeded: bool) -> tuple[bool, bool]:
        return self._get_physical_owner().record_writer_result(peer_rank, succeeded)

    @property
    def resources_drained(self) -> bool:
        return self._get_physical_owner().resources_drained

    def print_perf_info(self, peer_rank: int, instance_name: str, instance_rank: int):
        if self._perf_timer is None:
            return
        assert self._unique_rid is not None
        perf_log_manager.log_recv_task_perf(
            self._unique_rid,
            peer_rank,
            instance_name,
            instance_rank,
            self._perf_timer,
        )


class RankInfoRegistration:
    """One executor-owned registration shared by requests for the same CTX endpoint."""

    def __init__(self, receiver: Receiver, endpoint: str):
        self._receiver = receiver
        self._endpoint = endpoint
        self._steps = receiver._register_sender(
            endpoint, time.monotonic() + receiver._rank_info_timeout_s, self
        )
        self._users = 0
        self.blocking = False
        self.collecting = False
        self.error: str | None = None
        self._outcome: RankInfo | Exception | None = None

    @property
    def detached(self) -> bool:
        return self._users == 0

    def acquire(self) -> None:
        self._users += 1

    def release(self) -> None:
        """Discovery can be cancelled, but CTX may still apply a sent registration."""
        self._users -= 1
        if self.detached and not self.collecting:
            self.close()

    def close(self) -> None:
        self._receiver._registrations.pop(self._endpoint, None)
        self._steps.close()
        self._outcome = None

    def drain(self) -> None:
        if self.detached and self.poll():
            self.close()

    def wait(self) -> RankInfo:
        """Wait for success or a known failure, leaving late replies for the executor."""
        self.blocking = True
        try:
            while not self.poll():
                if self.error is not None:
                    raise PeerRegistrationError(
                        f"{self.error} Retry the request and see context worker logs."
                    )
            if isinstance(self._outcome, Exception):
                raise self._outcome
            assert self._outcome is not None
            return self._outcome
        finally:
            self.blocking = False

    def poll(self) -> bool:
        """Only a finished registration can vote, even if another caller drove it to completion."""
        if self._outcome is not None:
            return True
        try:
            self.error = next(self._steps)
        except StopIteration as done:
            self.error = None
            self._outcome = done.value
            return True
        except Exception as exc:
            # Even a transport or decoding failure must reach the symmetric vote.
            self.error = str(exc)
            self._outcome = exc
            return True
        return False


class Receiver(ReceiverBase):
    # Set once this rank's KV pool fabric export is attached to its RankInfo (or not wanted).
    _fabric_export_done = True
    _kv_binding_version = 0
    _rank_info_timeout_s = _FALLBACK_TX_OVERALL_TIMEOUT_S
    _sleep_tracker: SleepWriterTracker | None = None
    _check_sleep_progress = True
    require_admitted_route: bool = False
    _reap_at: float | None = None
    _sleep_fenced = False

    def __init__(
        self,
        peer_registrar: PeerRegistrar,
        agent: BaseTransferAgent,
        enforce_physical_ownership: bool = False,
        retirement_watchdog: Optional[RetirementWatchdog] = None,
        context_first_ownership: bool = False,
        rank_info_auth_key: Optional[bytes] = None,
        rank_info_timeout_s: float = _FALLBACK_TX_OVERALL_TIMEOUT_S,
    ):
        self._registrar = peer_registrar
        self._agent = agent
        self._enforce_physical_ownership = enforce_physical_ownership
        self._context_first_ownership = context_first_ownership
        self._retirement_watchdog = retirement_watchdog
        self._rank_info_auth_key = _validate_rank_info_auth_key(rank_info_auth_key)
        self._rank_info_timeout_s = rank_info_timeout_s
        self._dealers = {}
        self._sender_ep_instance_map = {}
        self._refresh_registrations: set[str] = set()
        self._registrations: dict[str, RankInfoRegistration] = {}
        # info_endpoint -> diagnostic message for peers that failed the
        # compatibility check. Requests targeting such a peer fail fast
        # without re-validating. Executor-thread-only access, no lock (same
        # discipline as _sender_ep_instance_map).
        self._incompatible_peers: dict[str, tuple[float, str]] = {}
        # Context-first protection has a narrower profile than legacy transfers;
        # its failures must not poison unrelated requests to the same endpoint.
        self._context_first_incompatible_peers: dict[str, str] = {}

        self._messenger = ZMQMessenger(mode="ROUTER")
        self._sessions = {}  # unique_rid -> RxSession
        self._sessions_lock = threading.Lock()  # Protects _sessions and _pre_cancelled_rids
        # unique_rid -> whether the peer asked, for cancels that arrive before the session exists.
        # Who asked is not recoverable from the id alone, and the two differ: a peer's cancel is a
        # transfer error, our own side's is an ordinary end.
        self._pre_cancelled_rids: dict[int, bool] = {}
        self._shutdown = False
        self._ownership_admission_lock = threading.Lock()
        self._recovery_sender: Optional[weakref.ReferenceType[Sender]] = None
        self._ownership_poisoned: Optional[Exception] = None
        self._fabric_export_lock = threading.Lock()
        self._fabric_export_done = not fabric_writer.fabric_write_enabled()

        self._start_listener()
        logger.info(f"Receiver init with endpoint: {self._messenger.endpoint}")

    def _ensure_fabric_export(self) -> None:
        """Attach the KV pool fabric export to this rank's info before it first registers."""
        if self._fabric_export_done:
            return
        with self._fabric_export_lock:
            if self._fabric_export_done:
                return
            rank_info = self._registrar.self_rank_info
            rank_info.fabric_export = fabric_writer.export_rank_pools(rank_info)
            self._fabric_export_done = True

    @property
    def endpoint(self):
        return self._messenger.endpoint

    def ownership_enabled(self, context_first: bool) -> bool:
        """Select physical protection for the locally qualified request workflow.

        Args:
            context_first: Whether the request uses context-first scheduling.

        Returns:
            Whether publication and retirement require ownership evidence.
        """
        return getattr(self, "_enforce_physical_ownership", False) or (
            getattr(self, "_context_first_ownership", False) and context_first
        )

    def shutdown(self):
        watchdog = getattr(self, "_retirement_watchdog", None)
        if watchdog is not None:
            watchdog.request_shutdown()
            watchdog.require_retired()
        with self._sessions_lock:
            if self._shutdown:
                return
            if any(
                (session := self._resolve_session_entry(rid, entry)) is not None
                and session._enforce_physical_ownership
                for rid, entry in self._sessions.items()
            ):
                raise RuntimeError("Receiver refuses shutdown while transfer ownership is active")
            self._shutdown = True
        for registration in list(self._registrations.values()):
            registration.close()
        for dealer in self._dealers.values():
            try:
                dealer.stop()
            except Exception as e:
                logger.warning(f"Failed to stop dealer during Receiver shutdown: {e}")
        self._dealers.clear()
        self._messenger.stop()

    def clear_session(self, unique_rid: int):
        with self._sessions_lock:
            self._sessions.pop(unique_rid, None)
            if self._sleep_tracker is not None:
                self._sleep_tracker.cancels.forget_live(unique_rid)

    def _get_ownership_admission_lock(self) -> threading.Lock:
        lock = getattr(self, "_ownership_admission_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._ownership_admission_lock = lock
        return lock

    def _acquire_ownership_admission(self) -> Callable[[], None]:
        lock = self._get_ownership_admission_lock()
        lock.acquire()
        watchdog = getattr(self, "_retirement_watchdog", None)
        if watchdog is not None and watchdog.fatal is not None:
            lock.release()
            raise RuntimeError("receiver retirement admission is closed")
        error = getattr(self, "_ownership_poisoned", None)
        if error is not None:
            lock.release()
            raise RuntimeError("receiver ownership admission is quarantined") from error
        return lock.release

    def _poison_ownership_locked(self, error: Exception) -> None:
        if getattr(self, "_ownership_poisoned", None) is None:
            self._ownership_poisoned = error

    def setup_session(self, rx_session: RxSession):
        release_admission = None
        if getattr(rx_session, "_enforce_physical_ownership", False):
            release_admission = self._acquire_ownership_admission()
        pre_cancel = False
        cancelled_by_peer = False
        try:
            with self._sessions_lock:
                if self._sleep_fenced:
                    raise ReceiveAdmissionFenced("KV receive admission is closed for sleep")
                if self._shutdown:
                    raise RuntimeError("cannot create an RxSession after Receiver shutdown")
                sender = self._live_recovery_sender()
                with sender._admission_lock if sender is not None else nullcontext():
                    if sender is not None and (sender._agent_failed or sender._shutdown_requested):
                        raise ReceiveAdmissionFenced(
                            "NIXL receive admission is closed during agent recovery"
                        )
                    if getattr(rx_session, "_enforce_physical_ownership", False):
                        self._sessions[rx_session.disagg_request_id] = rx_session
                    else:
                        self._sessions[rx_session.disagg_request_id] = weakref.ref(rx_session)
                if rx_session.disagg_request_id in self._pre_cancelled_rids:
                    pre_cancel = True
                    cancelled_by_peer = self._pre_cancelled_rids.pop(rx_session.disagg_request_id)
        finally:
            if release_admission is not None:
                release_admission()
        if pre_cancel:
            if getattr(rx_session, "_enforce_physical_ownership", False):
                rx_session.cancel_local(by_peer=cancelled_by_peer)
            else:
                rx_session.cancel(by_peer=cancelled_by_peer)

    def _get_session(self, unique_rid: Optional[int]) -> Optional["RxSession"]:
        with self._sessions_lock:
            session_entry = self._sessions.get(unique_rid)
        return self._resolve_session_entry(unique_rid, session_entry)

    @staticmethod
    def _resolve_session_entry(
        unique_rid: Optional[int],
        session_entry: Optional[Union["RxSession", weakref.ReferenceType["RxSession"]]],
    ) -> Optional["RxSession"]:
        if session_entry is None:
            return None
        if isinstance(session_entry, weakref.ReferenceType):
            session = session_entry()
            if session is None:
                logger.warning(f"RxSession {unique_rid} has been garbage collected")
            return session
        return session_entry

    def _build_recv_req_info(self, task: KVRecvTask) -> RecvReqInfo:
        self_ri = self._registrar.self_rank_info
        assert task._unique_rid is not None, "KVRecvTask unique_rid is None"
        # Some requests arrive with ctx_request_id None while disagg_request_id
        # is set; disagg_request_id is the receive-session key, so fall back to
        # it instead of failing here (nvbugs/6482576).
        sender_req_id = task._params.ctx_request_id
        if sender_req_id is None:
            sender_req_id = task._params.disagg_request_id
        if sender_req_id is None:
            # Not an assert: must survive python -O so a None id never reaches
            # RecvReqInfo.sender_req_id / the wire.
            raise ValueError(
                "both ctx_request_id and disagg_request_id are None for task "
                f"unique_rid={task._unique_rid}"
            )
        # Receiver's cached prefix is implicit in block_ids size; sender derives dst_start.
        return RecvReqInfo(
            sender_req_id=sender_req_id,
            instance_name=self_ri.instance_name,
            instance_rank=self_ri.instance_rank,
            block_ids_per_layer_groups=task._chunk.block_ids_per_layer_groups,
            kv_binding_version=getattr(self, "_kv_binding_version", 0),
            unique_rid=task._unique_rid,
            dst_start_token=None,
            aux_slot=task._aux_slot,
            slice_id=task.slice_id,
            context_first=task._params.schedule_style != DisaggScheduleStyle.GENERATION_FIRST,
            wants_no_submission_result=(
                not task._enforce_physical_ownership
                and getattr(getattr(self, "_agent", None), "bounce_enabled", False) is True
            ),
            prompt_embeds_digest=(
                getattr(task, "_prompt_embeds_digest", None)
                if task._params.schedule_style == DisaggScheduleStyle.GENERATION_FIRST
                else None
            ),
        )

    def dispatch_task(self, task: KVRecvTask) -> None:
        params = task._params
        logger.debug(
            f"Receiver.dispatch_task: unique_rid={task._unique_rid}, ctx_dp_rank={params.ctx_dp_rank}"
        )
        receiver_req = self._build_recv_req_info(task)
        sender_dp_rank = params.ctx_dp_rank
        protected_context_first = (
            task._enforce_physical_ownership
            and getattr(self, "_context_first_ownership", False)
            and params.schedule_style == DisaggScheduleStyle.CONTEXT_FIRST
        )
        try:
            info_endpoint = self._extract_info_endpoint(params) if protected_context_first else None
            if info_endpoint is not None:
                cached_error = self._context_first_incompatible_peers.get(info_endpoint)
                if cached_error is not None:
                    raise PeerIncompatibleError(cached_error)
            if self.require_admitted_route:
                # A probe can invalidate the route during the vote. Fail the start vote
                # instead of waiting for a fresh handshake while other ranks are blocked.
                peer_infos = self._cached_sender_info(self._extract_info_endpoint(params))
                if peer_infos is None:
                    raise ReceiveAdmissionFenced("Context route changed during RankInfo admission")
            else:
                peer_infos = self._get_sender_info(params)
            if info_endpoint is not None:
                try:
                    validate_context_first_peer(self._registrar.self_rank_info, peer_infos)
                except ValueError as error:
                    message = (
                        f"context peer at '{info_endpoint}' cannot provide requested KV "
                        f"lifecycle enforcement: {error}; restart this generation worker "
                        "to re-validate after correcting the peer configuration"
                    )
                    self._context_first_incompatible_peers[info_endpoint] = message
                    raise PeerIncompatibleError(message) from error
        except (PeerIncompatibleError, PeerRegistrationError, RankInfoAuthenticationError) as e:
            # Fail only this request via the normal transfer-error path
            # (task ERROR -> session ERROR -> WaitResult.FAILED ->
            # DISAGG_TRANS_ERROR), so one incompatible context peer does not
            # take down the whole generation worker. Keyed multi-rank receives
            # coordinate admission before publication; this handles local
            # dispatch failures. The async outcome consensus unions failures
            # only after the request reaches the completion-processing set.
            # The task is already in the session's _kv_tasks, and session._sender_endpoints is still
            # empty, so the unpublished owner can close locally.
            logger.error(
                "dispatch_task: context peer rejected, failing request "
                f"unique_rid={task._unique_rid}: {e}"
            )
            session = self._get_session(task._unique_rid)
            if session is None:
                # Closed and unregistered: no listener or executor path can reach this task any more.
                if task._enforce_physical_ownership:
                    task.cancel_unpublished()
                task.fail(e)
                return
            if task._enforce_physical_ownership:
                session.cancel_unpublished_task(task)
            with session.lock:
                task.fail(e)
            return

        if sender_dp_rank is not None:
            # Normal path: ctx_dp_rank is known, send to overlapping ranks.
            peer_overlap = self._registrar.get_peer_overlap(peer_infos, sender_dp_rank)
            task.expected_transfers = len(peer_overlap.ranks)
        else:
            # Gen-first with ADP: ctx_dp_rank unknown — broadcast REQUEST_DATA
            # to ALL ctx sender ranks so every DP group receives it.
            # get_peer_overlap returns ranks for one DP group (topology is
            # symmetric), so use dp_rank=0 as representative.
            dp_size = peer_infos.dp_size
            dp0_overlap = self._registrar.get_peer_overlap(peer_infos, 0)
            # Union of overlapping ranks across all DP groups for broadcast (deduplicated)
            all_ranks_set: set[int] = set(dp0_overlap.ranks)
            for dp in range(1, dp_size):
                all_ranks_set.update(self._registrar.get_peer_overlap(peer_infos, dp).ranks)
            all_ranks = list(all_ranks_set)
            logger.debug(
                f"Receiver.dispatch_task: ADP broadcast path, dp_size={dp_size}, "
                f"all_ranks={all_ranks}"
            )
            peer_overlap = type(dp0_overlap)(ranks=all_ranks)

            # A single DP group serves the broadcast request.
            task.expected_transfers = len(dp0_overlap.ranks)
        session = self._get_session(task._unique_rid)
        if session is None:
            raise RuntimeError(
                f"dispatch_task: RxSession {task._unique_rid} not found; "
                "session may have been closed before dispatch"
            )
        receiver_req_bytes = receiver_req.to_bytes()
        # One single-use token per writer rank: a KV result is trusted only if it
        # echoes the token handed to that writer here, so a forged result is dropped.
        task._kv_result_report_tokens = {
            rank: secrets.token_bytes(_KV_RESULT_REPORT_TOKEN_BYTES) for rank in peer_overlap.ranks
        }
        if not session._enforce_physical_ownership:
            with session._publication_lock:
                if self._sleep_tracker is not None:
                    sender = (peer_infos.instance_name, tuple(peer_infos.sender_endpoints))
                    if session._sleep_sender_info not in (None, sender):
                        raise PeerRegistrationError(
                            "Context instance changed during KV publication"
                        )
                    session._sleep_sender_info = sender
                task._writer_routes = peer_infos.sender_endpoints
                if not session.mark_transferring(task.slice_id):
                    return
                ranks = list(peer_overlap.ranks)
                for index, rank in enumerate(ranks):
                    if task._perf_timer is not None:
                        task._perf_timer.record_task_start(rank)
                    send_timestamp = None
                    if disagg_diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
                        with disagg_diagnostics.suppress_diagnostic_errors():
                            send_timestamp = disagg_diagnostics.capture_timestamp()
                    try:
                        endpoint = peer_infos.sender_endpoints[rank]
                        token = task._kv_result_report_tokens[rank]
                        if self._sleep_tracker is None:
                            self._request_sender_data(endpoint, receiver_req_bytes, token)
                        else:
                            self._request_sender_data(
                                endpoint,
                                receiver_req_bytes,
                                token,
                                writer=(peer_infos.instance_name, rank),
                            )
                        session._sender_endpoints.add(endpoint)
                    except (LookupError, _RequestNotSent) as error:
                        # Raised before any send, so this rank was never asked either.
                        session.withdraw_unasked_writers(task, ranks[index:], error)
                        raise
                    except Exception as error:
                        # A failed send may still have queued this rank's request.
                        # Later ranks were never asked, so none can return a token.
                        session._sender_endpoints.add(peer_infos.sender_endpoints[rank])
                        session.withdraw_unasked_writers(task, ranks[index + 1 :], error)
                        raise
                    if send_timestamp is not None:
                        with disagg_diagnostics.suppress_diagnostic_errors():
                            disagg_diagnostics.emit_event(
                                "gen_request_data_sent",
                                side="gen",
                                request_id=receiver_req.unique_rid,
                                request_id_scope=disagg_diagnostics.get_request_id_scope(
                                    task._params
                                ),
                                rank_info=self._registrar.self_rank_info,
                                slice_id=receiver_req.slice_id,
                                peer_rank=rank,
                                timestamp=send_timestamp,
                            )
            return

        peer_ranks = list(peer_overlap.ranks)
        sender_endpoints = {peer_infos.sender_endpoints[rank] for rank in peer_ranks}
        published_writers: set[int] = set()
        published_writer_timestamps: Optional[
            list[tuple[int, disagg_diagnostics.DiagnosticTimestamp]]
        ] = [] if disagg_diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED else None

        def publish_requests() -> None:
            for rank in peer_ranks:
                if task._perf_timer is not None:
                    task._perf_timer.record_task_start(rank)
                send_timestamp = None
                if published_writer_timestamps is not None:
                    with disagg_diagnostics.suppress_diagnostic_errors():
                        send_timestamp = disagg_diagnostics.capture_timestamp()
                published_writers.add(rank)
                try:
                    self._request_sender_data(
                        peer_infos.sender_endpoints[rank],
                        receiver_req_bytes,
                        task._kv_result_report_tokens[rank],
                    )
                except Exception:
                    published_writers.discard(rank)
                    raise
                if published_writer_timestamps is not None and send_timestamp is not None:
                    published_writer_timestamps.append((rank, send_timestamp))

        # Gen-first ADP publishes the destination to every eligible DP group,
        # but the qualified immutable-request, no-retry/no-reroute profile
        # admits exactly one group. Track that group's distinct terminal
        # writers by count instead of sealing the full broadcast union.
        writer_cohort = (
            set(peer_ranks) if sender_dp_rank is not None or peer_infos.dp_size == 1 else None
        )
        try:
            if not session.try_begin_transfer(
                task.slice_id,
                sender_endpoints,
                writer_cohort,
                writer_candidates=set(peer_ranks),
                publish=publish_requests,
                published_writers=published_writers,
            ):
                task.cancel_unpublished()
        finally:
            if published_writer_timestamps:
                with disagg_diagnostics.suppress_diagnostic_errors():
                    for rank, send_timestamp in published_writer_timestamps:
                        disagg_diagnostics.emit_event(
                            "gen_request_data_sent",
                            side="gen",
                            request_id=receiver_req.unique_rid,
                            request_id_scope=disagg_diagnostics.get_request_id_scope(task._params),
                            rank_info=self._registrar.self_rank_info,
                            slice_id=receiver_req.slice_id,
                            peer_rank=rank,
                            timestamp=send_timestamp,
                        )

    @staticmethod
    def _extract_info_endpoint(params: DisaggregatedParams) -> str:
        ep = params.ctx_info_endpoint
        if isinstance(ep, list):
            ep = ep[0] if ep else None
        if ep is None:
            raise ValueError("ctx_info_endpoint is required")
        return ep  # str (backward compat)

    def _live_recovery_sender(self) -> Optional[Sender]:
        sender_ref = getattr(self, "_recovery_sender", None)
        return sender_ref() if sender_ref is not None else None

    def _local_binding(self) -> tuple[int, int]:
        sender = self._live_recovery_sender()
        return (0 if sender is None else sender._agent_generation, self._kv_binding_version)

    def _get_or_connect_dealer(self, endpoint: Optional[str]):
        if endpoint is None:
            raise ValueError("Receiver: peer endpoint is None; peer may not have registered yet")
        if endpoint not in self._dealers:
            self._dealers[endpoint] = ZMQMessenger(mode="DEALER", endpoint=endpoint)
        return self._dealers[endpoint]

    def require_shared_progress_locked(self) -> None:
        """Refuse sleep until each incompatible context peer registers again."""
        incompatible = [
            endpoint
            for endpoint, peer in self._sender_ep_instance_map.items()
            if not peer.shared_ucx_progress
        ]
        if incompatible:
            # Recheck on the next request without dropping routes used by old writers.
            self._refresh_registrations.update(incompatible)
            raise RuntimeError(
                "KV sleep requires the C++ NIXL agent over UCX with handle retirement, "
                "PACT off and TRTLLM_NIXL_NUM_THREADS=0 on every context peer. "
                f"Peers {incompatible[:8]} did not confirm shared UCX progress. "
                "Register each upgraded peer before retrying release. Restart decode "
                "if both bootstrap and writer endpoints changed."
            )

    def invalidate_sender_locked(self, instance: str, endpoint: str) -> None:
        """Drop only mappings to the replaced writer while holding the sessions lock."""
        for bootstrap, peer in list(self._sender_ep_instance_map.items()):
            if peer.instance_name == instance and endpoint in peer.sender_endpoints:
                del self._sender_ep_instance_map[bootstrap]
                self._reap_at = 0.0

    def reap_dealers(self, *, force: bool = False) -> None:
        """Close superseded request sockets on the executor thread after their last user."""
        due = self._reap_at
        if due is None or (not force and time.monotonic() < due):
            return
        # The probe thread can invalidate a mapping, but only the executor closes sockets.
        with self._sessions_lock:
            unused = set(self._dealers)
            for peer in self._sender_ep_instance_map.values():
                unused.difference_update(peer.sender_endpoints)
            unmapped = len(unused)
            if unused:
                for rid, entry in self._sessions.items():
                    session = self._resolve_session_entry(rid, entry)
                    if session is not None:
                        unused.difference_update(session._sender_endpoints)
                assert self._sleep_tracker is not None
                self._sleep_tracker.exclude_writer_endpoints(unused)
            self._reap_at = (
                time.monotonic() + _DEALER_REAP_INTERVAL_S if len(unused) < unmapped else None
            )
            retired = [self._dealers.pop(endpoint) for endpoint in unused]
        for dealer in retired:
            try:
                dealer.stop()
            except zmq.ZMQError as error:
                logger.warning(f"Failed to close retired KV dealer at {dealer.endpoint}: {error}")

    def _cached_sender_info(self, info_endpoint: str) -> RankInfo | None:
        cached_rejection = self._incompatible_peers.get(info_endpoint)
        if cached_rejection is not None:
            recheck_at, message = cached_rejection
            if time.monotonic() < recheck_at:
                raise PeerIncompatibleError(message)
        if info_endpoint in getattr(self, "_refresh_registrations", ()):
            return None
        return self._sender_ep_instance_map.get(info_endpoint)

    def begin_rank_info(self, params: DisaggregatedParams) -> RankInfoRegistration | None:
        """Join a cold handshake, or return immediately for an already registered peer."""
        endpoint = self._extract_info_endpoint(params)
        if self._cached_sender_info(endpoint) is not None:
            return None
        return self._acquire_registration(endpoint)

    def _acquire_registration(self, endpoint: str) -> RankInfoRegistration:
        registration = self._registrations.get(endpoint)
        if registration is None:
            registration = RankInfoRegistration(self, endpoint)
            self._registrations[endpoint] = registration
        registration.acquire()
        return registration

    def _retry_unsent_cancels(self, tracker: SleepWriterTracker) -> None:
        batch = tracker.cancels.take_due()
        if batch is None:
            return
        live, closed = batch
        for rid, endpoints in live:
            session = self._get_session(rid)
            if session is not None:
                with session.lock:
                    session.notify_sleep_cancel_locked(endpoints, tracker)
        for key, cancel in closed:
            sent = self.send_cancel_to_senders(
                key[0],
                cancel.endpoints,
                nonblocking=True,
                receiver_identity=cancel.receiver_identity,
                writer=cancel.writer,
            )
            tracker.defer_unsent((key,), cancel.endpoints - sent)

    _next_rejection_poll = 0.0

    def _drain_writer_rejections(self, *, drain_all: bool = False) -> None:
        """Process stale-writer replies on the executor-owned publication sockets."""
        if not drain_all:
            now = time.monotonic()
            if now < self._next_rejection_poll:
                return
            self._next_rejection_poll = now + 0.05
        for endpoint, dealer in list(self._dealers.items()):
            remaining = None if drain_all else 32
            while remaining is None or remaining > 0:
                if remaining is not None:
                    remaining -= 1
                frames = dealer.try_receive()
                if not frames or not isinstance(frames, list):
                    break
                if len(frames) != 3 or frames[0] != MessageType.KV_AGENT_RESULT:
                    continue
                try:
                    rank, rid, slice_id, _, status, _ = _KV_RESULT_FRAME.unpack(frames[1])
                    if status != _AGENT_RESULT_CODE[AgentResult.NOT_SUBMITTED]:
                        continue
                    session = self._get_session(rid)
                    if session is not None and session._sleep_sender_info:
                        writer, routes = session._sleep_sender_info
                        if not (
                            0 <= rank < len(routes)
                            and routes[rank] == endpoint
                            and any(
                                task.slice_id == slice_id
                                and task._kv_result_report_tokens.get(rank) == frames[2]
                                for task in session._kv_tasks
                            )
                        ):
                            continue
                    else:
                        writer = self._sleep_tracker.rejected_writer(rid, rank, frames[2], endpoint)
                        if writer is None:
                            continue
                    self._process_kv_agent_result(b"", frames)
                    with self._sessions_lock:
                        self.invalidate_sender_locked(writer, endpoint)
                except (ValueError, KeyError, struct.error) as error:
                    logger.warning(f"Invalid KV writer rejection: {error}")

    def drain_rank_info_replies(self) -> None:
        """Progress abandoned registrations on the executor thread, without admission votes."""
        if self._sleep_tracker is not None:
            if self._sessions or self._sleep_tracker:
                self._drain_writer_rejections()
            self._retry_unsent_cancels(self._sleep_tracker)
            if self._sleep_tracker:
                sender = self._live_recovery_sender()
                if sender is not None and sender._agent_failed:
                    # The recovery thread cannot drive the executor's DEALER sockets.
                    self._sleep_tracker.retry(self)
            self.reap_dealers()
        if self._registrations:
            for registration in list(self._registrations.values()):
                registration.drain()

    def _get_sender_info(self, params: DisaggregatedParams) -> RankInfo:
        endpoint = self._extract_info_endpoint(params)
        if previous := self._registrations.get(endpoint):
            previous.drain()
        cached = self._cached_sender_info(endpoint)
        if cached is not None:
            return cached
        registration = self._acquire_registration(endpoint)
        try:
            return registration.wait()
        finally:
            registration.release()

    def _register_sender(
        self, info_endpoint: str, deadline: float, attempt: RankInfoRegistration
    ) -> Generator[str | None, None, RankInfo]:
        """Yield the failure observed so far while awaiting I/O, or block for direct callers."""

        def _record_incompatible(reason: object) -> PeerIncompatibleError:
            msg = (
                f"context peer at '{info_endpoint}' is incompatible: {reason} "
                f"(rechecked on a request after {_PEER_INCOMPATIBILITY_RECHECK_S:g}s)"
            )
            recheck_at = time.monotonic() + _PEER_INCOMPATIBILITY_RECHECK_S
            self._incompatible_peers[info_endpoint] = (recheck_at, msg)
            return PeerIncompatibleError(msg)

        if self._sleep_tracker is not None:
            self.reap_dealers(force=True)
        # A restart can keep the bootstrap address while changing any sender port.
        # Rediscover on each sleep refresh, including retries after a timeout.
        sender_info = (
            None
            if self._sleep_tracker is not None
            else self._sender_ep_instance_map.get(info_endpoint)
        )
        if sender_info is None:
            if self._kv_binding_version and (error := kv_refresh_fd_error(1)):
                raise PeerRegistrationError(error)
            sender_info = yield from self._fetch_sender_info(
                info_endpoint, deadline, attempt, _record_incompatible
            )
        writer_ranks = {}
        if self._sleep_tracker is not None:
            writer_ranks = {ep: rank for rank, ep in enumerate(sender_info.sender_endpoints)}
            if not writer_ranks or len(writer_ranks) != len(sender_info.sender_endpoints):
                raise PeerRegistrationError("KV sleep requires a distinct endpoint for each writer")
        self._ensure_fabric_export()
        while True:
            # Collect every old reply before resending on fresh connections, so CTX
            # cannot apply an outstanding registration after its replacement.
            with self._sessions_lock:
                generation = self._local_binding()
                # A missing ACK does not imply that CTX missed the previous descriptor.
                version = generation[1]
                local_info = self._registrar.self_rank_info
                if self._rank_info_timeout_s > Sender._STALE_REQ_INFO_TTL_S:
                    local_info = replace(local_info, receive_timeout_s=self._rank_info_timeout_s)
                challenge = None
                if self._sleep_tracker is not None:
                    challenge = secrets.token_bytes(_RANK_INFO_NONCE_BYTES)
                    local_info = replace(
                        local_info,
                        shared_ucx_progress=True if self._check_sleep_progress else None,
                        writer_challenge=challenge,
                    )
                registration = local_info.to_bytes()
            # Other requests may have consumed headroom since sleep was prepared.
            if version and (error := kv_refresh_fd_error(len(sender_info.sender_endpoints))):
                raise PeerRegistrationError(error)
            expected_ack = PeerBindingRefresh.ack(version)
            missing_progress: str | None = None
            pending_dealers: list[ZMQMessenger] = []
            registration_error: str | None = None

            def should_wait() -> bool:
                return attempt.blocking and (
                    registration_error is None or self._local_binding() != generation
                )

            try:
                for endpoint in sender_info.sender_endpoints:
                    dealer = ZMQMessenger(mode="DEALER", endpoint=endpoint)
                    pending_dealers.append(dealer)
                    message = [MessageType.REGISTER_RANK_INFO, registration]
                    if version:
                        message.append(
                            PeerBindingRefresh.proof(
                                self._rank_info_auth_key, endpoint, registration, version
                            )
                        )
                    dealer.send(message)
                attempt.collecting = True
                for response in receive_ready_replies(
                    pending_dealers, deadline=deadline, blocking=should_wait
                ):
                    if response is None:
                        yield (registration_error if self._local_binding() == generation else None)
                        continue
                    endpoint, reply = response
                    if (
                        challenge is not None
                        and len(reply) == 1
                        and reply[0].startswith(expected_ack)
                    ):
                        ack = expected_ack + PeerBindingRefresh.SHARED_PROGRESS
                        if not reply[0].startswith(ack):
                            ack = expected_ack
                            missing_progress = endpoint
                        expected = writer_registration_ack(
                            self._rank_info_auth_key,
                            challenge,
                            ack,
                            endpoint,
                            sender_info.instance_name,
                            writer_ranks[endpoint],
                        )
                        if not hmac.compare_digest(reply[0], expected):
                            registration_error = f"KV writer identity mismatch at '{endpoint}'."
                        continue
                    if reply == [expected_ack]:
                        missing_progress = endpoint
                        continue
                    legacy_ack = version and reply in (
                        [MessageType.REGISTER_RANK_INFO_ACK],
                        [b"REGISTER_RANK_INFO_REFRESH_ACK"],
                    )
                    if legacy_ack or reply == [MessageType.REGISTER_RANK_INFO_ERROR]:
                        with self._sessions_lock:
                            if self._local_binding() != generation:
                                continue
                            if legacy_ack:
                                raise _record_incompatible(
                                    f"sender rank at '{endpoint}' does not support versioned KV refresh. "
                                    "Upgrade the context worker before using KV sleep."
                                )
                            raise _record_incompatible(
                                f"sender rank at '{endpoint}' rejected registration. "
                                "See context worker logs."
                            )
                    if registration_error is not None:
                        continue
                    if reply == [MessageType.REGISTER_RANK_INFO_RETRYABLE_ERROR]:
                        registration_error = (
                            f"Peer registration failed transiently on sender endpoint '{endpoint}'."
                        )
                    else:
                        registration_error = (
                            f"Unexpected REGISTER_RANK_INFO reply from sender endpoint "
                            f"'{endpoint}'."
                        )
            except TimeoutError as error:
                prefix = f"{registration_error} " if registration_error else ""
                raise PeerRegistrationError(
                    f"{prefix}Peer registration timed out. {error}. "
                    "Retry the request and verify peer availability."
                ) from error
            finally:
                attempt.collecting = False
                # Handshake dealers are ephemeral: closing them on every exit
                # keeps the long-lived request/cancel dealers in self._dealers
                # untouched on agent-recovery re-registration and prevents any
                # late reply from a failed attempt from poisoning retries.
                for dealer in pending_dealers:
                    try:
                        dealer.stop()
                    except Exception as e:
                        logger.warning(
                            f"Failed to stop registration dealer for endpoint "
                            f"'{dealer.endpoint}': {e}"
                        )
            with self._sessions_lock:
                if self._local_binding() != generation:
                    if attempt.detached:
                        raise PeerRegistrationError("Registration superseded by agent recovery.")
                    if time.monotonic() >= deadline:
                        raise PeerRegistrationError(
                            "Peer registration timed out during agent recovery. Retry the request."
                        )
                    continue
                if registration_error is not None:
                    raise PeerRegistrationError(
                        f"{registration_error} Retry the request and see context worker logs."
                    )
                for endpoint, old in list(self._sender_ep_instance_map.items()):
                    if old.instance_name != sender_info.instance_name:
                        continue
                    if old.layout_epoch > sender_info.layout_epoch:
                        raise PeerRegistrationError("Stale context attention layout")
                    if old.layout_epoch < sender_info.layout_epoch:
                        del self._sender_ep_instance_map[endpoint]
                        self._refresh_registrations.discard(endpoint)
                        if self._sleep_tracker is not None:
                            self._reap_at = 0.0
                self._incompatible_peers.pop(info_endpoint, None)
                if self._sleep_tracker is not None and self._check_sleep_progress:
                    if missing_progress is not None:
                        reason = (
                            f"KV sleep requires shared UCX progress. Context endpoint "
                            f"'{missing_progress}' did not confirm it. Set TRTLLM_NIXL_NUM_THREADS=0 "
                            "on all context ranks with the C++ UCX agent, handle retirement and PACT off."
                        )
                        if version:
                            raise _record_incompatible(reason)
                        logger.warning(
                            f"{reason} Transfers can continue but KV release is blocked. "
                            "After a refused release, send a request to the upgraded peer "
                            "to refresh its registration before retrying release."
                        )
                    sender_info.shared_ucx_progress = missing_progress is None
                    if sender_info.shared_ucx_progress and getattr(
                        self, "_refresh_registrations", None
                    ):
                        # A moved bootstrap can replace its old route only if the
                        # same writer endpoints confirmed shared progress.
                        for bootstrap in tuple(self._refresh_registrations):
                            peer = self._sender_ep_instance_map.get(bootstrap)
                            if (
                                peer is not None
                                and not peer.shared_ucx_progress
                                and peer.sender_endpoints == sender_info.sender_endpoints
                            ):
                                del self._sender_ep_instance_map[bootstrap]
                                self._refresh_registrations.discard(bootstrap)
                                self._reap_at = 0.0
                    if info_endpoint in self._sender_ep_instance_map:
                        self._reap_at = 0.0
                self._sender_ep_instance_map[info_endpoint] = sender_info
                if getattr(self, "_refresh_registrations", None):
                    self._refresh_registrations.discard(info_endpoint)
            if self._sleep_tracker is not None:
                self.reap_dealers(force=True)
            return sender_info

    def _fetch_sender_info(
        self,
        info_endpoint: str,
        deadline: float,
        attempt: RankInfoRegistration,
        incompatible: Callable[[object], PeerIncompatibleError],
    ) -> Generator[None, None, RankInfo]:
        def receive_info() -> Generator[None, None, list[bytes]]:
            while True:
                remaining = deadline - time.monotonic()
                try:
                    return messenger.receive(
                        timeout_ms=max(0, int(remaining * 1000)) if attempt.blocking else 0
                    )
                except TimeoutError:
                    if attempt.blocking or remaining <= 0:
                        raise
                yield

        logger.info(f"Registering peer in first request to endpoint '{info_endpoint}'")
        messenger = ZMQMessenger(mode="DEALER", endpoint=info_endpoint)
        try:
            messenger.send([MessageType.REQUEST_INSTANCE_INFO])
            message = yield from receive_info()
            if message == [MessageType.AUTHENTICATION_ERROR]:
                raise RankInfoAuthenticationError(
                    "RankInfo authentication challenge unavailable: server is busy; retry the request"
                )
            if self._rank_info_auth_key is None:
                if message and message[0] == MessageType.AUTHENTICATION_CHALLENGE:
                    raise RankInfoAuthenticationError(
                        "Context peer requires RankInfo authentication: configure the same "
                        "internal_request_auth_key on communicating peers"
                    )
                if len(message) != 1:
                    raise RankInfoAuthenticationError("Invalid unauthenticated RankInfo response")
            else:
                if (
                    len(message) != 2
                    or message[0] != MessageType.AUTHENTICATION_CHALLENGE
                    or len(message[1]) != _RANK_INFO_NONCE_BYTES
                ):
                    raise RankInfoAuthenticationError(
                        "Invalid RankInfo authentication challenge: both peers must enable "
                        "authentication with matching internal_request_auth_key values and "
                        "use compatible versions"
                    )
                nonce = message[1]
                messenger.send(
                    [
                        MessageType.REQUEST_INSTANCE_INFO,
                        nonce,
                        _rank_info_auth_tag(self._rank_info_auth_key, info_endpoint, nonce),
                    ]
                )
                message = yield from receive_info()
                if message == [MessageType.AUTHENTICATION_ERROR]:
                    raise RankInfoAuthenticationError(
                        "RankInfo authentication failed: challenge expired or proof rejected; "
                        "retry the request and verify matching internal_request_auth_key values"
                    )
        except TimeoutError as error:
            raise RankInfoAuthenticationError(
                "RankInfo exchange timed out; retry the request and verify peer availability"
            ) from error
        finally:
            messenger.stop()

        # Peer compatibility gates: preflight CTX rank 0's RankInfo before
        # opening dealers, then verify every CTX rank accepts
        # REGISTER_RANK_INFO so an incompatible non-zero stage cannot slip
        # into _sender_ep_instance_map.
        try:
            # from_bytes rejects a peer on another protocol version.
            sender_info = RankInfo.from_bytes(message[0])
            validate_protocol_version(sender_info)
            self._registrar.validate_dkv_topology(sender_info)
            self._registrar.validate_bounded_replay_compatible(sender_info)
            self._registrar.validate_swa_scale_compatible(sender_info)
            self._registrar.validate_cache_layout(sender_info)
        except ValueError as e:
            raise incompatible(e) from e

        return sender_info

    def send_cancel_to_senders(
        self,
        unique_rid: int,
        sender_endpoints: set[str],
        *,
        nonblocking: bool = False,
        receiver_identity: tuple[str, int] | None = None,
        writer: tuple[str, bytes] | None = None,
        live_session: RxSession | None = None,
    ) -> set[str]:
        """Notify senders and return only successfully queued endpoints.

        Args:
            unique_rid: Immutable receive identity.
            sender_endpoints: Writers that still need cancellation notification.
            nonblocking: Skip even a busy local send lock. Never wait for socket capacity.
            receiver_identity: Original receive rank for cancellation after session retirement.
            writer: Original context instance and publication token after retirement.
            live_session: Session holding the per-rank tokens during cancellation.
        """
        if not sender_endpoints:
            return set()
        message = [MessageType.CANCEL_SESSION, str(unique_rid).encode("ascii")]
        if receiver_identity is None:
            live_session = self._get_session(unique_rid)
            if live_session is not None:
                rank_info = self._registrar.self_rank_info
                receiver_identity = (rank_info.instance_name, rank_info.instance_rank)
        if receiver_identity is not None:
            name, rank = receiver_identity
            message.extend([name.encode(), str(rank).encode("ascii")])
        sent = set()
        for endpoint in sender_endpoints:
            try:
                if self._sleep_tracker is not None:
                    # Only publication opens a route. A late cancel must never recreate it.
                    dealer = self._dealers.get(endpoint)
                    if dealer is None:
                        continue
                    if live_session is not None and live_session._sleep_sender_info:
                        name, routes = live_session._sleep_sender_info
                        tokens = live_session.cancel_tokens(routes.index(endpoint))
                        if not tokens:
                            continue
                        # Try every slice even when one send encounters backpressure.
                        queued = True
                        for token in tokens:
                            queued &= dealer.try_send([*message, name.encode(), token])
                        if not queued:
                            continue
                    else:
                        frames = [*message, writer[0].encode(), writer[1]] if writer else message
                        if not dealer.try_send(frames):
                            continue
                else:
                    dealer = self._get_or_connect_dealer(endpoint)
                    if not dealer.try_send(message, wait_for_lock=not nonblocking):
                        continue
                sent.add(endpoint)
            except Exception as e:
                logger.warning(f"send_cancel_to_senders: failed for rid={unique_rid}: {e}")
        return sent

    def run_without_live_sessions(self, action: Callable[[], None]) -> bool:
        """Run ``action`` unless a receive session may still hold published destinations.

        ``action`` runs under the lock ``setup_session`` admits under, so no receive is
        admitted between the check and ``action``.

        Returns:
            Whether ``action`` ran.
        """
        with self._sessions_lock:
            if self._sleep_tracker or any(
                not isinstance(entry, weakref.ReferenceType) or entry() is not None
                for entry in self._sessions.values()
            ):
                return False
            action()
            return True

    def _start_listener(self):
        def handle_message(messages: list[bytes]) -> bool:
            send_id = messages[0]
            msg = messages[1:]
            match msg[0]:
                case MessageType.TERMINATION:
                    return False
                case MessageType.KV_AGENT_RESULT:
                    try:
                        self._process_kv_agent_result(send_id, msg)
                    except Exception as e:
                        logger.error(f"Receiver: error handling KV_AGENT_RESULT: {e}")
                case MessageType.AUX_AGENT_RESULT:
                    try:
                        self._process_aux_agent_result(send_id, msg)
                    except Exception as e:
                        logger.error(f"Receiver: error handling AUX_AGENT_RESULT: {e}")
                case MessageType.SESSION_QUIESCED:
                    try:
                        self._process_session_quiesced(msg)
                    except Exception as e:
                        logger.error(f"Receiver: error handling SESSION_QUIESCED: {e}")
                case MessageType.CANCEL_SESSION:
                    try:
                        self._handle_cancel_session(msg)
                    except Exception as e:
                        logger.error(f"Receiver: error handling CANCEL_SESSION: {e}")
                case _:
                    logger.error(f"Receiver received unknown message type: {msg[0]}")
            return True

        self._messenger.start_listener(handle_message)

    def _process_session_quiesced(self, message: list[bytes]) -> None:
        """Settle a routed cancellation even if the request has already retired."""
        peer_rank, unique_rid = int(message[1]), int(message[2])
        token = message[3] if len(message) == 4 else None
        session = self._get_session(unique_rid)
        if session is not None:
            if (
                self._sleep_tracker is None
                or not session._sleep_sender_info
                or (token is not None and token == session.writer_token(peer_rank))
            ):
                session.process_session_quiesced(peer_rank)
        if (session is None or session._closed) and self._sleep_tracker:
            self._sleep_tracker.acknowledge(unique_rid, peer_rank, token)

    def _handle_cancel_session(self, message: list[bytes]):
        unique_rid = int(message[1])
        session = None
        with self._sessions_lock:
            session_entry = self._sessions.get(unique_rid)
            session = self._resolve_session_entry(unique_rid, session_entry)
            if session is None:
                # Parked with the peer as who asked: the session built afterwards reads its
                # cancellation from here, and an id on its own would read as a local cancel.
                self._pre_cancelled_rids[unique_rid] = True
        if session is not None:
            if message[2:] == [b"FAILED"]:
                # Failure intent is not proof that the published writers have retired.
                session.record_recovery_failure(RuntimeError("CTX transfer agent unavailable"))
            if session._enforce_physical_ownership:
                session.cancel_local(by_peer=True)
            else:
                session.cancel(by_peer=True)

    def _process_kv_agent_result(self, _send_id: bytes, message: list[bytes]):
        if message[0] != MessageType.KV_AGENT_RESULT:
            logger.error(
                f"_process_kv_agent_result: unexpected msg_type={message[0]!r}, expected KV_AGENT_RESULT"
            )
            return
        if len(message) != 3:
            logger.error("_process_kv_agent_result: malformed KV result, dropping")
            return
        peer_rank, unique_rid, receiver_slice_id, is_last_slice, status_code, transfer_size = (
            _KV_RESULT_FRAME.unpack(message[1])
        )
        kv_result_report_token = message[2]
        session = self._get_session(unique_rid)
        if disagg_diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
            with disagg_diagnostics.suppress_diagnostic_errors():
                diagnostic_result = _AGENT_RESULT_BY_CODE.get(status_code)
                disagg_diagnostics.emit_event(
                    "gen_writer_result_received",
                    side="gen",
                    request_id=unique_rid,
                    request_id_scope=(
                        disagg_diagnostics.get_request_id_scope(session._base_args.params)
                        if session is not None
                        else "unknown"
                    ),
                    rank_info=self._registrar.self_rank_info,
                    slice_id=receiver_slice_id,
                    peer_rank=peer_rank,
                    outcome=(
                        diagnostic_result.value.lower()
                        if diagnostic_result is not None
                        else f"unknown:{status_code}"
                    ),
                    is_last_slice=is_last_slice,
                    transfer_bytes=transfer_size,
                    session_found=session is not None,
                )
        agent_result = _AGENT_RESULT_BY_CODE[status_code]
        if session is not None:
            session.process_kv_agent_result(
                peer_rank,
                receiver_slice_id,
                is_last_slice,
                agent_result,
                kv_result_report_token,
                transfer_size=transfer_size,
            )
        # close() may have transferred the token to the receiver while the
        # listener was waiting for the session lock.
        if (
            (session is None or session._closed)
            and self._sleep_tracker
            and (
                agent_result in (AgentResult.NOT_SUBMITTED, AgentResult.FAILED_QUIESCED)
                or (agent_result == AgentResult.SUCCESS and is_last_slice)
            )
            and self._sleep_tracker.retire(
                unique_rid,
                peer_rank,
                WriteMetaType.KV,
                kv_result_report_token,
                unsubmitted=agent_result == AgentResult.NOT_SUBMITTED,
            )
        ):
            return
        if session is None:
            logger.warning(
                f"_process_kv_agent_result: session {unique_rid} not found (already closed?), dropping status"
            )

    def _process_aux_agent_result(self, _send_id: bytes, message: list[bytes]):
        if len(message) < 5:
            logger.error("_process_aux_agent_result: malformed auxiliary result, dropping")
            return
        _msg_type, peer_rank, unique_rid = decode_message(message[:3])
        peer_rank = int(peer_rank)
        unique_rid = int(unique_rid)
        session = self._get_session(unique_rid)
        if (session is None or session._closed) and self._sleep_tracker:
            if (
                len(message) <= 6
                and message[3] in (b"SUCCESS", b"FAILED_QUIESCED")
                and self._sleep_tracker.retire(unique_rid, peer_rank, WriteMetaType.AUX, message[4])
            ):
                return
        if session is None:
            logger.warning(
                f"_process_aux_agent_result: session {unique_rid} not found (already closed?), dropping status"
            )
            return
        # Trust the result only if it echoes a report token this receiver gave
        # that writer for this request; anything else is dropped unseen.
        with session.lock:
            expected_tokens = [
                task._kv_result_report_tokens.get(peer_rank) for task in session._kv_tasks
            ]
        if not any(
            token is not None and secrets.compare_digest(token, message[4])
            for token in expected_tokens
        ):
            logger.warning(
                f"_process_aux_agent_result: result for request {unique_rid} from writer "
                f"{peer_rank} does not match its report token, dropping"
            )
            return
        try:
            result = AgentResult(message[3].decode("ascii"))
        except (UnicodeDecodeError, ValueError):
            result = None
        if result in (None, AgentResult.NOT_SUBMITTED) or len(message) > 6:
            logger.error(
                f"_process_aux_agent_result: malformed auxiliary result for request "
                f"{unique_rid} from writer {peer_rank}; failing the auxiliary transfer"
            )
            # A malformed result does not prove the write stopped, so an owned
            # destination stays retained until the writer settles it.
            session.process_aux_agent_result(
                peer_rank,
                AgentResult.IN_DOUBT
                if session._aux_physical_owner is not None
                else AgentResult.FAILED,
            )
            return
        first_gen_log_probs = None
        if len(message) == 6 and result != AgentResult.SUCCESS:
            # Only a SUCCESS carries logprobs; the status itself is still the
            # writer's evidence, so it is kept.
            logger.error(
                f"_process_aux_agent_result: request {unique_rid} from writer {peer_rank}: "
                f"first-token logprobs on a {result.name} result, ignoring them"
            )
        elif len(message) == 6:
            # The writer is authenticated, so a bad logprobs frame fails its
            # result rather than leaving the request to time out.
            try:
                first_gen_log_probs = _unpack_first_gen_log_probs(message[5])
            except (ValueError, TypeError, msgpack.UnpackException) as error:
                logger.error(
                    f"_process_aux_agent_result: request {unique_rid} from writer "
                    f"{peer_rank}: {error}; failing the auxiliary transfer"
                )
                result = AgentResult.FAILED
        session.process_aux_agent_result(peer_rank, result, first_gen_log_probs=first_gen_log_probs)
        if (
            session._closed
            and self._sleep_tracker
            and result in (AgentResult.SUCCESS, AgentResult.FAILED_QUIESCED)
        ):
            self._sleep_tracker.retire(unique_rid, peer_rank, WriteMetaType.AUX, message[4])

    def _request_sender_data(
        self,
        endpoint: str,
        receiver_info_bytes: bytes,
        kv_result_report_token: bytes,
        *,
        writer: tuple[str, int] | None = None,
    ):
        # receiver_info serialized once and reused for every peer rank (block-table msgpack isn't free at fan-out).
        # The report token is per-writer, so it travels as its own frame.
        logger.debug("Sending data request to endpoint '%s'", endpoint)
        try:
            messenger = self._get_or_connect_dealer(endpoint)
        except Exception as error:
            raise _RequestNotSent(f"no connection to sender endpoint {endpoint!r}") from error
        message = [MessageType.REQUEST_DATA, receiver_info_bytes, kv_result_report_token]
        if writer is not None:
            message.append(msgpack.packb(writer))
        # Cancels share this DEALER. A stalled writer must not block the scheduler.
        if not messenger.try_send(message, wait_for_lock=True):
            raise _RequestNotSent(f"KV sender queue full or busy at {endpoint!r}")

    def __del__(self):
        try:
            self.shutdown()
        except Exception as e:
            logger.warning(f"Receiver.__del__: exception during shutdown: {e}")

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb):
        self.shutdown()


class RxSession(RxSessionBase):
    cancelled_by_peer: bool = False
    """Only meaningful once the session is CANCELLED."""

    _failure_cancel_notified: bool

    def __init__(
        self,
        request_id: int,
        params: DisaggregatedParams,
        receiver: Receiver,
        aux_buffer: Optional[AuxBuffer] = None,
        timeout_s: Optional[float] = None,
        prompt_len: Optional[int] = None,
        *,
        retirement_watchdog: Optional[RetirementWatchdog] = None,
        prompt_embeds_digest: Optional[bytes],
    ):
        super().__init__(receiver, SessionArgsBase(params, prompt_len=prompt_len))
        self._timeout_s = timeout_s
        self._need_aux = params.schedule_style == DisaggScheduleStyle.GENERATION_FIRST
        self._prompt_embeds_digest = prompt_embeds_digest
        # The first accepted auxiliary SUCCESS's first-token logprobs.
        self._first_gen_log_probs: Optional[list] = None
        self._enforce_physical_ownership = Receiver.ownership_enabled(
            receiver, params.schedule_style == DisaggScheduleStyle.CONTEXT_FIRST
        )
        self._receiver: Receiver  # narrow base class type for Pylance
        self.request_id = request_id
        self._retirement = None
        if retirement_watchdog is not None and self._enforce_physical_ownership:
            if timeout_s is None:
                raise ValueError("deadline retirement requires the transfer timeout")
            self._retirement = retirement_watchdog.create_owner(request_id, "receive", timeout_s)
        self._aux_buffer = aux_buffer
        self.aux_slot = None
        try:
            if aux_buffer is not None:
                self.aux_slot = aux_buffer.alloc_slot().id
        except Exception:
            if self._retirement is not None:
                self._retirement.close()
            raise
        self._exception: Optional[Exception] = None
        self._closed = False
        self._terminal_status: Optional[SessionStatus] = None
        # When this failed receive started waiting on its remaining writers, and whether that
        # wait has run out (see failed_receive_awaits_writers).
        self._writer_wait_start: Optional[float] = None
        self._writer_wait_expired = False
        # Set when the writer wait expires with an auxiliary writer still silent.
        self._aux_slot_quarantined = False
        self.transfer_start_time = None
        self.transfer_end_time = None
        self.kv_cache_size_bytes: int = 0
        self._kv_tasks: list[KVRecvTask] = []
        self._aux_count = 0
        self._aux_expected_writers = 0
        self._aux_writer_reports: set[int] = set()
        self._legacy_quiesced_writers: set[int] = set()
        self._uses_legacy_bounce = (
            not self._enforce_physical_ownership
            and getattr(getattr(receiver, "_agent", None), "bounce_enabled", False) is True
        )
        self._recovery_failed = False
        self._aux_status: TaskStatus = TaskStatus.INIT
        self._publication_may_have_escaped = False
        self._aux_physical_owner: Optional[_ReceiveOperationOwner] = None
        if self._enforce_physical_ownership and self._need_aux:
            self._aux_physical_owner = _ReceiveOperationOwner(self._retirement)
            self._aux_physical_owner.begin_publication()
        self._sender_endpoints: set[str] = set()
        self._sleep_sender_info: tuple[str, tuple[str, ...]] | None = None
        self._cancelled_sender_endpoints: set[str] = set()
        self._cancel_notification_started = False
        self.partial_publication = False
        # Serialize REQUEST_DATA publication with cancellation notification
        # without holding the session state lock across a potentially blocking
        # network send. The ordering is publication -> cancellation whenever
        # publication wins the state transition.
        self._publication_lock = threading.Lock()
        self.lock = threading.Lock()
        self._logical_outcomes = _LogicalOutcomes(self._retirement)
        self._aux_logical_index = (
            self._logical_outcomes.add_task()
            if self._retirement is not None and self._need_aux
            else None
        )
        try:
            self._receiver.setup_session(self)
        except Exception:
            if self._aux_physical_owner is not None:
                self._aux_physical_owner.cancel_unpublished()
            if self._retirement is not None:
                self._retirement.close()
            with self._receiver._sessions_lock:
                session_entry = self._receiver._sessions.get(self.disagg_request_id)
                if (
                    self._receiver._resolve_session_entry(self.disagg_request_id, session_entry)
                    is self
                ):
                    self._receiver._sessions.pop(self.disagg_request_id, None)
            if self._aux_buffer is not None and self.aux_slot is not None:
                self._aux_buffer.free_slot(self.aux_slot)
                self.aux_slot = None
            self._closed = True
            raise

    @property
    def disagg_request_id(self) -> int:
        return get_wire_request_id(self._base_args.params, self.request_id)

    @contextmanager
    def _ownership_evidence_guard(self) -> Iterator[None]:
        get_lock = getattr(self._receiver, "_get_ownership_admission_lock", None)
        if not self._enforce_physical_ownership or get_lock is None:
            yield
            return
        with get_lock():
            yield

    def _poison_receiver_ownership(self, error: Exception) -> None:
        poison = getattr(self._receiver, "_poison_ownership_locked", None)
        if poison is not None:
            poison(error)

    def _record_ownership_evidence_error(self, error: Exception) -> None:
        """Record a fatal ownership-evidence error and close receiver admission."""
        self._logical_outcomes.fail(error)
        self._exception = error
        if self._terminal_status is None:
            self._terminal_status = SessionStatus.ERROR
        self._poison_receiver_ownership(error)

    @property
    def status(self) -> SessionStatus:
        if getattr(self, "_retirement", None) is not None:
            terminal = self._logical_outcomes.terminal
            if terminal is not None:
                return terminal.status
        if self._terminal_status is not None:
            return self._terminal_status
        if self._exception is not None or any(t.status == TaskStatus.ERROR for t in self._kv_tasks):
            return SessionStatus.ERROR
        if self._kv_tasks:
            kv_all_transferred = all(t.status == TaskStatus.TRANSFERRED for t in self._kv_tasks)
            aux_done = not self._need_aux or self._aux_status == TaskStatus.TRANSFERRED
            if kv_all_transferred and aux_done:
                retirement = getattr(self, "_retirement", None)
                if retirement is not None and not retirement.is_complete:
                    return SessionStatus.TRANSFERRING
                return SessionStatus.TRANSFERRED
            if kv_all_transferred or any(
                t.status == TaskStatus.TRANSFERRING for t in self._kv_tasks
            ):
                return SessionStatus.TRANSFERRING
        return SessionStatus.INIT

    def _timeout_progress_description(self) -> str:
        """Describe local receive evidence without polling lifecycle or backend state.

        Counts include KV and AUX owners. Publication and writer results do
        not establish when the remote sender submitted work to its backend.

        Returns:
            Observation-time local evidence, with remote submission unknown.
        """
        if not self.lock.acquire(blocking=False):
            return "progress_at_observation=unavailable(session_busy) ctx_submission=unknown"
        try:
            owners = [task._physical_owner for task in self._kv_tasks]
            if self._aux_physical_owner is not None:
                owners.append(self._aux_physical_owner)
            publication_escaped = self._publication_may_have_escaped
        finally:
            self.lock.release()
        prefix = "progress_at_observation=rx ctx_submission=unknown"
        if not self._enforce_physical_ownership:
            return f"{prefix} receive_phases=unavailable(ownership_disabled)"
        prefix += f" publication_may_have_escaped={publication_escaped}"
        counts = dict.fromkeys(
            (
                "unpublished_owners",
                "publication_pending",
                "expected_writer_results",
                "received_writer_results",
                "in_doubt_writers",
                "unavailable_owners",
            ),
            0,
        )
        for owner in owners:
            if owner is None:
                counts["unpublished_owners"] += 1
                continue
            if not owner._lock.acquire(blocking=False):
                counts["unavailable_owners"] += 1
                continue
            try:
                counts["unpublished_owners"] += owner._expected_writers is None
                counts["publication_pending"] += owner._publication_pending
                counts["expected_writer_results"] += owner._expected_writers or 0
                counts["received_writer_results"] += len(owner._writer_results)
                counts["in_doubt_writers"] += len(owner._in_doubt_writers)
            finally:
                owner._lock.release()
        phases = ",".join(f"{name}={count}" for name, count in counts.items())
        return f"{prefix} receive_phases=[{phases}]"

    def try_begin_transfer(
        self,
        slice_id: int,
        sender_endpoints: set[str],
        writer_cohort: Optional[set[int]] = None,
        *,
        writer_candidates: Optional[set[int]] = None,
        publish: Optional[Callable[[], None]] = None,
        published_writers: Optional[set[int]] = None,
    ) -> bool:
        """Seal and publish a writer cohort unless cancellation won first."""
        if publish is not None and published_writers is None:
            raise ValueError("publication must track successfully queued writers")
        with self._publication_lock:
            # Only metadata and publication reservation use the admission gate.
            # Network I/O must not hold the arbiter needed by the watchdog.
            retirement = getattr(self, "_retirement", None)
            with (
                self._ownership_evidence_guard(),
                self.lock,
                retirement.lock if retirement is not None else nullcontext(),
            ):
                if self._closed or self._terminal_status is not None:
                    return False
                error = getattr(self._receiver, "_ownership_poisoned", None)
                if error is not None:
                    raise RuntimeError("receiver ownership admission is quarantined") from error
                task = self._kv_tasks[slice_id]
                owners = [task._get_physical_owner()]
                if self._aux_physical_owner is not None:
                    owners.append(self._aux_physical_owner)
                unpublished = [owner for owner in owners if owner._expected_writers is None]
                try:
                    for owner in owners:
                        owner.seal_writer_cohort(
                            task.expected_transfers,
                            writer_cohort,
                            published_writers=writer_candidates,
                        )
                    if retirement is not None and not retirement.expose(*owners):
                        raise RuntimeError("destination retirement admission is closed")
                except Exception:
                    # No send has run for this reservation. Roll back only new
                    # owners; AUX may already belong to an earlier published slice.
                    for owner in unpublished:
                        owner.abort_publication(set())
                    raise
                task.status = TaskStatus.TRANSFERRING
                self._sender_endpoints.update(sender_endpoints)
            if publish is not None:
                assert published_writers is not None
                self._publication_may_have_escaped = True
                try:
                    publish()
                    expected_publication = (
                        writer_candidates if writer_candidates is not None else writer_cohort
                    )
                    if (
                        expected_publication is not None
                        and published_writers != expected_publication
                    ):
                        raise RuntimeError("publication did not queue the complete writer cohort")
                except Exception:
                    # ZMQ delivers multipart messages atomically. A successful
                    # send transfers responsibility to that writer; a failed
                    # send does not. Retain only the successfully queued prefix
                    # and wait for each of those writers to settle.
                    task.abort_publication(published_writers)
                    if self._aux_physical_owner is not None:
                        self._aux_physical_owner.abort_publication(published_writers)
                    raise
            task.finish_publication()
            if self._aux_physical_owner is not None:
                self._aux_physical_owner.finish_publication()
            return True

    def withdraw_unasked_writers(
        self, task: KVRecvTask, ranks: list[int], error: Exception
    ) -> None:
        """Stop awaiting writers that were never sent ``task``'s REQUEST_DATA."""
        with self.lock:
            for rank in ranks:
                task._kv_result_report_tokens.pop(rank, None)
            task._unsubmitted_writers.update(ranks)
            self.partial_publication = bool(self._sender_endpoints)
            # A partial fan-out must never count as a successful full transfer.
            if not task._kv_result_report_tokens:
                task.expected_transfers = 0
                task.fail(error)
            if self._need_aux and task.slice_id == 0:
                self._aux_expected_writers = min(
                    self._aux_expected_writers, len(task._kv_result_report_tokens)
                )

    def mark_transferring(self, slice_id: int, writer_cohort: Optional[set[int]] = None) -> bool:
        if not self._enforce_physical_ownership:
            with self.lock:
                if self._closed or self._terminal_status is not None:
                    return False
                task = self._kv_tasks[slice_id]
                if self._need_aux and slice_id == 0:
                    self._aux_expected_writers = task.expected_transfers
                task._legacy_published = True
                task.status = TaskStatus.TRANSFERRING
            return True
        if writer_cohort is None:
            raise ValueError("ownership-mode publication requires an explicit writer cohort")
        if not self.try_begin_transfer(slice_id, set(), writer_cohort):
            raise RuntimeError(
                f"RxSession {self.disagg_request_id} became terminal before publication"
            )
        return True

    def receive(self, chunk: Chunk, expected_write_bytes: Optional[int] = None) -> None:
        if self.transfer_start_time is None:
            self.transfer_start_time = tensorrt_llm.bindings.global_steady_clock_now()
        if self._enforce_physical_ownership:
            task = self.prepare_receive(chunk, expected_write_bytes=expected_write_bytes)
            if task is not None:
                self.dispatch_prepared_receive(task)
            return
        params = self._base_args.params
        slice_id = len(self._kv_tasks)
        task = KVRecvTask(
            self.disagg_request_id,
            chunk,
            slice_id,
            params,
            aux_slot=self.aux_slot,
            expected_write_bytes=expected_write_bytes,
        )
        task.bind_logical_outcomes(self._logical_outcomes)
        task._enforce_physical_ownership = self._enforce_physical_ownership
        task._prompt_embeds_digest = self._prompt_embeds_digest
        self._kv_tasks.append(task)
        self._receiver.dispatch_task(task)

    def prepare_receive(
        self, chunk: Chunk, expected_write_bytes: Optional[int] = None
    ) -> Optional[KVRecvTask]:
        """Create an unpublished task under the cancellation linearization lock."""
        with self.lock:
            if self._closed or self._terminal_status is not None:
                return None
            params = self._base_args.params
            task = KVRecvTask(
                self.disagg_request_id,
                chunk,
                len(self._kv_tasks),
                params,
                aux_slot=self.aux_slot,
                expected_write_bytes=expected_write_bytes,
            )
            task.bind_logical_outcomes(self._logical_outcomes)
            task._enforce_physical_ownership = self._enforce_physical_ownership
            task._prompt_embeds_digest = self._prompt_embeds_digest
            task.begin_publication()
            self._kv_tasks.append(task)
            if self._retirement is not None and chunk.is_last:
                self._logical_outcomes.seal()
            return task

    def kv_write_verified(self) -> bool:
        """True when every KV task's published destination bytes are attested written.

        This is the admission predicate for verified-range KV block reuse: a
        session whose writers merely reported SUCCESS without covering the
        published byte range (skipped, partial, or misrouted writes) is not
        verified, and the received range must not be committed to the reuse
        tree. An empty session (nothing received) is never verified.
        """
        with self.lock:
            if not self._kv_tasks:
                return False
            return all(task.write_verified for task in self._kv_tasks)

    def dispatch_prepared_receive(self, task: KVRecvTask) -> None:
        try:
            self._receiver.dispatch_task(task)
        except Exception as error:
            self.cancel_unpublished_task(task)
            self.fail_admission(error)
            raise

    def fail_admission(self, error: Exception) -> None:
        """Fail logical admission without releasing possibly published destinations."""
        with self.lock:
            self._logical_outcomes.fail(error)
            self._exception = error
            if self._terminal_status is None:
                self._terminal_status = SessionStatus.ERROR
            for task in self._kv_tasks:
                if task.status == TaskStatus.INIT:
                    if self._enforce_physical_ownership:
                        task.cancel_unpublished()
                    task.fail(error)
            if self._aux_physical_owner is not None and not self._publication_may_have_escaped:
                self._aux_physical_owner.cancel_unpublished()

    def cancel_unpublished_task(self, task: KVRecvTask) -> bool:
        cancelled = task.cancel_unpublished()
        if self._aux_physical_owner is not None:
            self._aux_physical_owner.cancel_unpublished()
        return cancelled

    def process_kv_agent_result(
        self,
        peer_rank: int,
        receiver_slice_id: int,
        is_last_slice: bool,
        status: AgentResult,
        kv_result_report_token: bytes = b"",
        transfer_size: int = 0,
    ):
        with self._ownership_evidence_guard(), self.lock:
            if self._retirement is not None and self._closed:
                return
            # Signed 64-bit field from the wire: a negative or out-of-range
            # index must raise, not select another task by Python wraparound.
            if not 0 <= receiver_slice_id < len(self._kv_tasks):
                raise ValueError(
                    f"Receiver got receiver_slice_id={receiver_slice_id} but only has "
                    f"{len(self._kv_tasks)} receive task(s) for request {self.request_id}. "
                    f"The sender echoes this index back from RecvReqInfo, so it must "
                    f"address a task this receiver posted."
                )
            task = self._kv_tasks[receiver_slice_id]
            # Trust the result only if it echoes the token this receiver gave
            # that writer; an unknown writer or a wrong token is dropped.
            expected_token = task._kv_result_report_tokens.get(peer_rank)
            if expected_token is None or not secrets.compare_digest(
                expected_token, kv_result_report_token
            ):
                raise ValueError(
                    f"KV result for request {self.request_id} slice={receiver_slice_id} "
                    f"does not match the report token published for writer {peer_rank}"
                )
            if status == AgentResult.NOT_SUBMITTED:
                if self._enforce_physical_ownership:
                    raise RuntimeError("unexpected no-submission evidence")
                if peer_rank in task._writer_reports:
                    return
                task._unsubmitted_writers.add(peer_rank)
                if not is_last_slice:
                    # An expired candidate can report quiescence while its ADP peer is still serving.
                    return
                task.fail(RuntimeError("CTX fenced this destination before submission"))
                if self._terminal_status is None:
                    self._terminal_status = SessionStatus.ERROR
                return
            if status not in (
                AgentResult.SUCCESS,
                AgentResult.FAILED,
                AgentResult.IN_DOUBT,
                AgentResult.FAILED_QUIESCED,
            ):
                raise ValueError(
                    f"Session {self.request_id} received unknown task status: {status.value}"
                )
            if status == AgentResult.IN_DOUBT:
                if not self._enforce_physical_ownership:
                    raise RuntimeError(
                        "received IN_DOUBT evidence without physical ownership enabled"
                    )
                try:
                    accepted = task.record_writer_in_doubt(peer_rank)
                except Exception as error:
                    task.fail(error)
                    self._record_ownership_evidence_error(error)
                    raise
                if not accepted:
                    return
                error = RuntimeError(
                    f"KV transfer quiescence is unproven for request {self.request_id} "
                    f"slice={receiver_slice_id} peer_rank={peer_rank}"
                )
                task.fail(error)
                self._record_ownership_evidence_error(error)
                return
            if status == AgentResult.FAILED_QUIESCED and not self._enforce_physical_ownership:
                task._drained_writers.add(peer_rank)
                status = AgentResult.FAILED
            elif status == AgentResult.FAILED_QUIESCED:
                try:
                    task.record_writer_settlement(peer_rank)
                except Exception as error:
                    self._record_ownership_evidence_error(error)
                    raise
                return
            if self._enforce_physical_ownership:
                if status == AgentResult.FAILED or is_last_slice:
                    try:
                        accepted, all_succeeded = task.record_writer_result(
                            peer_rank, status == AgentResult.SUCCESS
                        )
                    except Exception as error:
                        task.fail(error)
                        self._record_ownership_evidence_error(error)
                        raise
                    if not accepted:
                        return
                else:
                    all_succeeded = False
            else:
                all_succeeded = False
                # A failure and a last-slice success are both one writer's terminal word.
                if status == AgentResult.FAILED or is_last_slice:
                    accepted, all_succeeded = task.note_writer_report(
                        peer_rank, status == AgentResult.SUCCESS
                    )
                    if not accepted:
                        return
            self.kv_cache_size_bytes += transfer_size
            if status == AgentResult.SUCCESS:
                # Verified-range accounting: transfer_size is the sender's
                # attestation of destination bytes actually submitted and
                # completed for this chunk (0 unless the write completed).
                task.verified_write_bytes += transfer_size
                # Once every expected writer has reported success for the last slice, complete the
                # task and log perf, unless the task has already failed.
                if is_last_slice and all_succeeded and task.status != TaskStatus.ERROR:
                    destination_timestamp = None
                    if disagg_diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
                        with disagg_diagnostics.suppress_diagnostic_errors():
                            destination_timestamp = disagg_diagnostics.capture_timestamp()
                    task.complete()
                    # Record completion before best-effort diagnostics.
                    if all(t.status == TaskStatus.TRANSFERRED for t in self._kv_tasks):
                        self.transfer_end_time = tensorrt_llm.bindings.global_steady_clock_now()
                    ri = self._receiver._registrar.self_rank_info
                    try:
                        if task._perf_timer is not None:
                            task._perf_timer.record_task_end(peer_rank)
                        task.print_perf_info(peer_rank, ri.instance_name, ri.instance_rank)
                    except Exception as e:  # perf is best-effort; never block completion
                        logger.warning(
                            f"KV transfer perf logging failed for request {self.request_id} "
                            f"slice={receiver_slice_id}: {e}"
                        )
                    if destination_timestamp is not None:
                        with disagg_diagnostics.suppress_diagnostic_errors():
                            disagg_diagnostics.emit_event(
                                "gen_destination_complete",
                                side="gen",
                                request_id=self.disagg_request_id,
                                request_id_scope=disagg_diagnostics.get_request_id_scope(
                                    task._params
                                ),
                                local_request_id=self.request_id,
                                rank_info=ri,
                                slice_id=receiver_slice_id,
                                peer_rank=peer_rank,
                                outcome="completed",
                                timestamp=destination_timestamp,
                            )
                    logger.debug(
                        f"KV transfer complete for request {self.request_id} "
                        f"slice={receiver_slice_id}"
                    )
            elif status == AgentResult.FAILED:
                detail = (
                    f"KV transfer failed for request {self.request_id} "
                    f"slice={receiver_slice_id} "
                    f"peer_rank={peer_rank} is_last_slice={is_last_slice} "
                    f"(reported by remote agent; see sender-side log for nixl_status)"
                )
                logger.error(detail)
                task.fail(RuntimeError(detail))
                if self._terminal_status is None:  # Don't overwrite CANCELLED with ERROR
                    self._terminal_status = SessionStatus.ERROR

    def process_aux_agent_result(
        self, peer_rank: int, status: AgentResult, first_gen_log_probs: Optional[list] = None
    ):
        # Aux is session-level (not per-slice); expected_transfers is identical
        # across all kv_tasks, so any task provides the right count.
        with self._ownership_evidence_guard(), self.lock:
            if self._retirement is not None and self._closed:
                return
            if not self._kv_tasks:
                logger.warning(
                    f"Aux result received before any KV tasks for request {self.request_id}"
                )
                return
            task = self._kv_tasks[0]
            all_succeeded = False
            if status == AgentResult.IN_DOUBT:
                if self._aux_physical_owner is None:
                    raise RuntimeError(
                        "received auxiliary IN_DOUBT evidence without physical ownership enabled"
                    )
                try:
                    accepted = self._aux_physical_owner.record_writer_in_doubt(peer_rank)
                except Exception as error:
                    self._aux_status = TaskStatus.ERROR
                    self._record_ownership_evidence_error(error)
                    raise
                if not accepted:
                    return
                error = RuntimeError(
                    f"auxiliary transfer quiescence is unproven for request "
                    f"{self.request_id} peer_rank={peer_rank}"
                )
                self._aux_status = TaskStatus.ERROR
                self._record_ownership_evidence_error(error)
                return
            if status == AgentResult.FAILED_QUIESCED:
                if self._aux_physical_owner is None:
                    raise RuntimeError("received auxiliary settlement without ownership enabled")
                try:
                    self._aux_physical_owner.record_writer_settlement(peer_rank)
                except Exception as error:
                    self._record_ownership_evidence_error(error)
                    raise
                return
            if self._aux_physical_owner is not None:
                try:
                    accepted, all_succeeded = self._aux_physical_owner.record_writer_result(
                        peer_rank, status == AgentResult.SUCCESS
                    )
                except Exception as error:
                    self._aux_status = TaskStatus.ERROR
                    self._record_ownership_evidence_error(error)
                    raise
                if not accepted:
                    return
            elif status in (AgentResult.SUCCESS, AgentResult.FAILED):
                if peer_rank in self._aux_writer_reports:
                    return
                if task._kv_result_report_tokens and peer_rank not in task._kv_result_report_tokens:
                    return
                self._aux_writer_reports.add(peer_rank)
            if status == AgentResult.SUCCESS:
                if self._first_gen_log_probs is None:
                    self._first_gen_log_probs = first_gen_log_probs
                self._aux_count += 1

                if (self._aux_physical_owner is not None and all_succeeded) or (
                    self._aux_physical_owner is None and self._aux_count == task.expected_transfers
                ):
                    self._aux_status = TaskStatus.TRANSFERRED
                    aux_logical_index = getattr(self, "_aux_logical_index", None)
                    if aux_logical_index is not None:
                        self._logical_outcomes.complete(aux_logical_index)
                elif self._aux_count > task.expected_transfers:
                    self._aux_status = TaskStatus.ERROR
                    self._exception = RuntimeError(
                        f"Session {self.request_id} received too many aux transfers"
                    )
                    self._logical_outcomes.fail(self._exception)
                    if self._terminal_status is None:
                        self._terminal_status = SessionStatus.ERROR
                    logger.error(str(self._exception))
            elif status == AgentResult.FAILED:
                self._aux_status = TaskStatus.ERROR
                self._exception = RuntimeError(f"Session {self.request_id} aux transfer failed")
                self._logical_outcomes.fail(self._exception)
                if self._terminal_status is None:
                    self._terminal_status = SessionStatus.ERROR
            else:
                raise ValueError(
                    f"Session {self.request_id} received unknown aux send status: {status}"
                )

    @property
    def exception(self) -> Optional[Exception]:
        return self._exception

    def unpack_aux(self, request: LlmRequest) -> None:
        """Read token data from the aux buffer slot into the given request."""
        assert self._aux_buffer is not None, "No aux_buffer set for this session"
        assert self.aux_slot is not None, "No aux_slot set for this session"
        first_gen_tokens, draft_tokens, (prompt_tokens, cached_tokens) = (
            self._aux_buffer.get_slot_data(self.aux_slot)
        )
        request.py_first_gen_tokens = first_gen_tokens  # type: ignore[attr-defined]
        request.py_draft_tokens = draft_tokens  # type: ignore[attr-defined]
        if request.py_disaggregated_params is not None and self._first_gen_log_probs is not None:
            request.py_disaggregated_params.first_gen_log_probs = self._first_gen_log_probs
            # The request-format conversion keys each score by its token.
            request.py_disaggregated_params.first_gen_tokens = list(first_gen_tokens)
        if request.py_disaggregated_params is not None:
            request.py_disaggregated_params.ctx_usage = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": 0,
                "total_tokens": prompt_tokens,
                "prompt_tokens_details": {
                    "cached_tokens": cached_tokens,
                },
            }

    def is_completed(self) -> bool:
        """Non-blocking check: has the transfer completed successfully?

        One read of ``status`` answers both halves at one instant. Asking the KV handles and the
        auxiliary handle separately would compose two instants, and retirement feeds a cross-rank
        consensus that must not see a combination which never held.
        """
        return self.status is SessionStatus.TRANSFERRED and (
            not self._enforce_physical_ownership or self.resources_drained()
        )

    @property
    def timed_out(self) -> bool:
        """Whether a deadline or blocking wait committed a timeout outcome."""
        terminal = self._logical_outcomes.terminal
        return terminal is not None and terminal.timed_out

    def has_failed(self) -> bool:
        """Non-blocking check: has the transfer failed or been cancelled?"""
        return self.status in (SessionStatus.ERROR, SessionStatus.CANCELLED)

    def resources_drained(self) -> bool:
        if not self._enforce_physical_ownership:
            if self._bounce_writers_pending():
                return False
            cancelled = self._terminal_status == SessionStatus.CANCELLED
            writing = any(
                self._legacy_outstanding_writers(task)
                if cancelled and task._legacy_published and task._kv_result_report_tokens
                else task.status == TaskStatus.TRANSFERRING
                for task in self._kv_tasks
            )
            return not writing and not self._terminal_aux_awaits_writers()
        retirement = getattr(self, "_retirement", None)
        if retirement is not None and not retirement.can_retire():
            return False
        kv_drained = all(task.resources_drained for task in self._kv_tasks)
        aux_drained = self._aux_physical_owner is None or self._aux_physical_owner.resources_drained
        return kv_drained and aux_drained

    def _legacy_outstanding_writers(
        self, task: KVRecvTask, *, require_physical_proof: bool = False
    ) -> set[int]:
        reports = task._writer_reports.keys()
        if self._uses_legacy_bounce or require_physical_proof:
            if task.status == TaskStatus.TRANSFERRED:
                return set()
            reports = {rank for rank, succeeded in task._writer_reports.items() if succeeded}
        return (
            task._kv_result_report_tokens.keys()
            - reports
            - self._legacy_quiesced_writers
            - task._unsubmitted_writers
            - task._drained_writers
        )

    def _outstanding_aux_writers(self, task: KVRecvTask) -> set[int]:
        return (
            task._kv_result_report_tokens.keys()
            - self._aux_writer_reports
            - self._legacy_quiesced_writers
            - task._unsubmitted_writers
        )

    def _track_unproven_writers(self, tracker: SleepWriterTracker) -> tuple[tuple[int, int], ...]:
        """Keep unproven publications after logical failure, under the session lock."""
        if self.status == SessionStatus.TRANSFERRED or self._uses_legacy_bounce:
            return ()
        pending: dict[tuple[int, int], set[tuple[WriteMetaType, bytes]]] = {}
        for task in self._kv_tasks:
            if not task._legacy_published:
                continue
            ranks = self._legacy_outstanding_writers(task, require_physical_proof=True)
            for rank in ranks:
                pending.setdefault((self.disagg_request_id, rank), set()).add(
                    (WriteMetaType.KV, task._kv_result_report_tokens[rank])
                )
            if task.slice_id == 0 and self._aux_slot_quarantined:
                for rank in self._outstanding_aux_writers(task):
                    pending.setdefault((self.disagg_request_id, rank), set()).add(
                        (WriteMetaType.AUX, task._kv_result_report_tokens[rank])
                    )
        if not pending:
            return ()
        rank = self._receiver._registrar.self_rank_info
        tracker.track(
            pending,
            (rank.instance_name, rank.instance_rank),
            self._sender_endpoints,
            self._sleep_sender_info,
        )
        return tuple(pending)

    def _bounce_writers_pending(self) -> bool:
        return self._uses_legacy_bounce and (
            any(
                task._legacy_published and self._legacy_outstanding_writers(task)
                for task in self._kv_tasks
            )
            or self._terminal_aux_awaits_writers()
        )

    def record_recovery_failure(self, error: Exception) -> None:
        """Latch failure before drain cancellation can claim the outcome."""
        with self.lock:
            self._logical_outcomes.fail(error)
            self._recovery_failed = self._logical_outcomes.failed

    @property
    def recovery_failed(self) -> bool:
        return getattr(self, "_recovery_failed", False)

    @property
    def committed_failure(self) -> bool:
        return self._logical_outcomes.failed

    def _terminal_aux_awaits_writers(self) -> bool:
        if self._aux_expected_writers == 0 or (
            self._writer_wait_expired and not self._uses_legacy_bounce
        ):
            return False
        first_task = self._kv_tasks[0]
        if (
            self._terminal_status == SessionStatus.CANCELLED
            or self._legacy_quiesced_writers
            or first_task._unsubmitted_writers
        ):
            tokens = first_task._kv_result_report_tokens
            if not tokens:
                return len(self._aux_writer_reports) < self._aux_expected_writers
            return bool(self._outstanding_aux_writers(first_task))
        return (
            self._logical_outcomes.failed
            and len(self._aux_writer_reports) < self._aux_expected_writers
        )

    def cancel_local(self, by_peer: bool = False) -> bool:
        """Commit cancellation under the same lock used for publication."""
        retirement = getattr(self, "_retirement", None)
        if retirement is not None:
            retirement.request_drain("peer cancellation" if by_peer else "cancellation")
        with self.lock:
            # A later cancellation must still notify peers after logical failure.
            # The logical arbiter preserves whichever outcome already committed.
            if self._terminal_status == SessionStatus.CANCELLED:
                return False
            self._logical_outcomes.cancel(by_peer)
            self._terminal_status = SessionStatus.CANCELLED
            # Who asked is not recoverable later, and the two differ: the peer asking is a transfer
            # error, our own side asking is an ordinary end.
            self.cancelled_by_peer = by_peer
            exc = RuntimeError(f"RxSession {self.disagg_request_id} cancelled")
            for task in self._kv_tasks:
                if task.status == TaskStatus.INIT:
                    if self._enforce_physical_ownership:
                        task.cancel_unpublished()
                    task.fail(exc)
            if self._aux_physical_owner is not None and not self._publication_may_have_escaped:
                self._aux_physical_owner.cancel_unpublished()
            return True

    def capture_cancel_targets(self) -> set[str]:
        with self.lock:
            return set(self._sender_endpoints)

    def writer_token(self, rank: int) -> bytes | None:
        for task in self._kv_tasks:
            if token := task._kv_result_report_tokens.get(rank):
                return token
        return None

    def cancel_tokens(self, rank: int) -> list[bytes]:
        """Bounce senders replay a refusal or a drain proof for each published slice."""
        if not self._uses_legacy_bounce or len(self._kv_tasks) <= 1:
            token = self.writer_token(rank)
            return [token] if token is not None else []
        return [
            task._kv_result_report_tokens[rank]
            for task in self._kv_tasks
            if task._legacy_published
            and (
                rank in self._legacy_outstanding_writers(task)
                or (
                    task.slice_id == 0
                    and self._terminal_aux_awaits_writers()
                    and rank in self._outstanding_aux_writers(task)
                )
            )
        ]

    def notify_sleep_cancel_locked(self, targets: set[str], tracker: SleepWriterTracker) -> None:
        """Queue live cancellations under the session lock and track backpressure."""
        if self._closed:
            return
        targets = targets - self._cancelled_sender_endpoints
        if self._sleep_sender_info is not None:
            # No context session exists for a refused publication. Sending a
            # pre-cancel for it would fence a fresh retry ID indefinitely.
            targets = targets - {
                endpoint
                for rank, endpoint in enumerate(self._sleep_sender_info[1])
                if all(rank in task._unsubmitted_writers for task in self._kv_tasks)
            }
        if not targets:
            return
        rid = self.disagg_request_id
        receiver = self._receiver
        rank = receiver._registrar.self_rank_info
        # Pass the identity directly so the nonblocking send needs no session lookup.
        sent = receiver.send_cancel_to_senders(
            rid,
            targets,
            nonblocking=True,
            receiver_identity=(rank.instance_name, rank.instance_rank),
            live_session=self,
        )
        self._record_cancel_send(targets, sent)
        tracker.cancels.update_live(rid, targets, sent)

    _cancel_window_ms = 10
    _cancel_retry_interval_s = 0.25
    _next_cancel_retry = 0.0
    _next_unsent_retry = math.inf

    def _record_cancel_send(self, targets: set[str], sent: set[str]) -> None:
        if sent:
            self._cancelled_sender_endpoints.update(sent)
        if targets <= self._cancelled_sender_endpoints:
            self._next_unsent_retry = math.inf
        elif self._next_unsent_retry == math.inf:
            # Retry once on the next poll before backing off a full socket.
            self._next_unsent_retry = 0.0
        else:
            # Stagger blocked requests and back off independently of ACK replay.
            now_ms = int(time.monotonic() * 1000)
            delay_ms = 1 + (self.disagg_request_id - now_ms) % self._cancel_window_ms
            self._cancel_window_ms = min(1000, self._cancel_window_ms * 2)
            self._next_unsent_retry = (now_ms + delay_ms) / 1000

    def _retry_unsettled_writers_locked(self) -> set[str]:
        """Return the published routes still missing KV or AUX retirement evidence."""
        now = time.monotonic()
        if now < self._next_cancel_retry:
            return set()
        if self._cancelled_sender_endpoints and self._sleep_sender_info is None:
            self._cancel_retry_interval_s = min(4.0, 2 * self._cancel_retry_interval_s)
        self._next_cancel_retry = now + self._cancel_retry_interval_s
        if not self._cancelled_sender_endpoints:
            return set()
        replay: set[str] = set()
        for task in self._kv_tasks:
            if not task._legacy_published:
                continue
            pending = self._legacy_outstanding_writers(task)
            if task.slice_id == 0 and self._terminal_aux_awaits_writers():
                pending.update(self._outstanding_aux_writers(task))
            # A rank can have a different route in each published slice.
            routes = self._sleep_sender_info[1] if self._sleep_sender_info else task._writer_routes
            replay.update(routes[rank] for rank in pending)
        return replay

    def notify_cancel(
        self,
        sender_endpoints: Optional[set[str]] = None,
        *,
        nonblocking: bool = False,
        force: bool = False,
    ) -> None:
        """Notify writers after publication, retaining unsent endpoints for retry.

        Args:
            sender_endpoints: Explicit targets or the session's published writers.
            nonblocking: Do not wait for publication serialization or socket capacity.
            force: Retry unsent cancellations during the bounded shutdown drain.
        """
        if nonblocking and sender_endpoints is None and not force:
            # Skip locks and endpoint copies between retries. Explicit targets
            # and the first notification still serialize with publication.
            now = time.monotonic()
            if now < self._next_unsent_retry and (
                now < self._next_cancel_retry
                or (not self._cancelled_sender_endpoints and self._next_unsent_retry != math.inf)
            ):
                return
        if not self._publication_lock.acquire(blocking=not nonblocking):
            return
        try:
            if sender_endpoints is None:
                sender_endpoints = self.capture_cancel_targets()
            with self.lock:
                self._cancel_notification_started = True
                replay = (
                    set()
                    if self._enforce_physical_ownership
                    else self._retry_unsettled_writers_locked()
                )
                if (
                    isinstance(self._receiver, Receiver)
                    and self._receiver._sleep_tracker is not None
                ):
                    self._cancelled_sender_endpoints.difference_update(replay)
                    self.notify_sleep_cancel_locked(sender_endpoints, self._receiver._sleep_tracker)
                    return
            # A replay failure must not move an already queued cancel to the fast retry path.
            sender_endpoints = sender_endpoints - (self._cancelled_sender_endpoints - replay)
            if nonblocking:
                if not sender_endpoints:
                    return
                sent = self._receiver.send_cancel_to_senders(
                    self.disagg_request_id, sender_endpoints, nonblocking=True
                )
            else:
                sent = self._receiver.send_cancel_to_senders(
                    self.disagg_request_id, sender_endpoints
                )
            self._record_cancel_send(sender_endpoints, sent)
        finally:
            self._publication_lock.release()

    def process_session_quiesced(self, peer_rank: int) -> None:
        """Settle missing pieces only after every published candidate fences writes."""
        with self._ownership_evidence_guard(), self.lock:
            if self._closed or not self._cancel_notification_started or not self.has_failed():
                return
            if not self._enforce_physical_ownership:
                # A bounce failure can resolve the sender before a receiver scatter finishes.
                # Keep the legacy writer wait for this transport.
                if not self._uses_legacy_bounce:
                    self._legacy_quiesced_writers.add(peer_rank)
                return
            owners = [task._get_physical_owner() for task in self._kv_tasks]
            if self._aux_physical_owner is not None:
                owners.append(self._aux_physical_owner)
            try:
                for owner in owners:
                    if owner._expected_writers is not None and not owner._cancelled_unpublished:
                        owner.record_session_quiesced(peer_rank)
            except Exception as error:
                self._record_ownership_evidence_error(error)
                raise

    def cancel(self, by_peer: bool = False) -> bool:
        """Cancel locally, then notify every writer without holding the lock.

        ``True`` if the ask went out; ``False`` means the session had already ended.
        """
        if not self.cancel_local(by_peer=by_peer):
            return False
        self.notify_cancel()
        return True

    def has_transferring_tasks(self) -> bool:
        """True while a destination accessor may remain active.

        cancel_request() must return False while this is True.
        """
        return not self.resources_drained() or self.failed_receive_awaits_writers()

    # A failed receive waits at most this many transfer timeouts for its remaining writers.
    _WRITER_WAIT_TIMEOUT_MULTIPLIER = 2

    def failed_receive_awaits_writers(self) -> bool:
        """Whether this failed receive must stay open for writers that have not stopped.

        Without physical ownership the first writer's FAILED fails the receive, while the
        other writers it asked may still be writing into its pages, so retiring it then could
        hand those pages to another request mid-write. A live writer ends with a result or a
        CANCEL_SESSION, at the latest when its own context-side transfer deadline expires,
        which comes before ``_WRITER_WAIT_TIMEOUT_MULTIPLIER`` transfer timeouts. A writer
        still silent then is presumed gone (e.g. its process died), and the receive is let go
        rather than pinning its pages and slot on a worker that may never act on its own
        receive timeout. The hold covers cancellation too: a client abort or a timeout that
        cancels the receive after it failed must not free it early either (``cancel_request``
        refuses while ``has_transferring_tasks``). A receive cancelled before it failed is
        not held. Polled from the executor thread.
        """
        # A deadline cannot prove that a failed bounce writer stopped scattering.
        if self._bounce_writers_pending():
            return self.has_failed()
        if self._enforce_physical_ownership or not self._logical_outcomes.failed:
            return False
        aux_outstanding = self._terminal_aux_awaits_writers()
        # A bounce AUX writer reports only after its scatter drained.
        if aux_outstanding and self._uses_legacy_bounce:
            return True
        if self._writer_wait_expired:
            return False
        if not aux_outstanding and not any(
            self._legacy_outstanding_writers(task)
            if (self._legacy_quiesced_writers or task._unsubmitted_writers)
            and task._kv_result_report_tokens
            else task.reports_outstanding
            for task in self._kv_tasks
        ):
            return False
        # A partially published request can still be queued on a live context rank.
        # Its receive deadline cannot prove that the rank has fenced the destination.
        if self.partial_publication or self._timeout_s is None or self._timeout_s <= 0:
            return True
        now = time.monotonic()
        if self._writer_wait_start is None:
            self._writer_wait_start = now
        waited_s = now - self._writer_wait_start
        if waited_s <= self._timeout_s * self._WRITER_WAIT_TIMEOUT_MULTIPLIER:
            return True
        self._writer_wait_expired = True
        self._aux_slot_quarantined = aux_outstanding
        logger.warning(
            f"RxSession {self.disagg_request_id}: a writer has not reported {waited_s:.0f}s "
            "after the receive failed; retiring it without that writer's result"
        )
        return False

    def _failed_wait_result(self) -> Optional[WaitResult]:
        if not self._enforce_physical_ownership:
            return None if self.failed_receive_awaits_writers() else WaitResult.FAILED
        return WaitResult.FAILED if self.resources_drained() else None

    def _completed_wait_result(self) -> Optional[WaitResult]:
        if getattr(self, "_retirement", None) is not None and not self.is_completed():
            return None
        return WaitResult.COMPLETED

    def wait_complete(self, blocking: bool = False) -> Optional[WaitResult]:
        """Poll or block until transfer completes.

        With blocking=False (default): polls non-blockingly; returns None if
        any KV task or aux is not yet done — caller should re-poll next cycle.
        With blocking=True: waits up to _timeout_s for each task.
        Returns WaitResult.COMPLETED on full success, WaitResult.FAILED on error/timeout.
        """
        if self.has_failed() and self._enforce_physical_ownership:
            return self._failed_wait_result()
        if not blocking:
            # Use task.status instead of task.wait(timeout=0): task.complete()
            # sets status before event, so a GIL switch between the two steps
            # can cause asymmetric TP-rank completion and an allgather deadlock.
            for task in self._kv_tasks:
                if task.status == TaskStatus.TRANSFERRED:
                    continue
                if task.status == TaskStatus.ERROR:
                    return self._failed_wait_result()
                return None  # task not yet done; re-poll next cycle
        else:
            timeout = self._timeout_s
            for task in self._kv_tasks:
                if self._sleep_sender_info is None:
                    done = task.wait(timeout=timeout)
                else:
                    deadline = None if timeout is None else time.monotonic() + timeout
                    while True:
                        remaining = (
                            0.05
                            if deadline is None
                            else min(0.05, max(0, deadline - time.monotonic()))
                        )
                        done = task.wait(timeout=remaining)
                        if done:
                            break
                        self._receiver._drain_writer_rejections()
                        if deadline is not None and time.monotonic() >= deadline:
                            done = task.is_done
                            break
                if not done:
                    self._logical_outcomes.timeout()
                    return self._failed_wait_result()
                if task.status == TaskStatus.ERROR:
                    return self._failed_wait_result()
        if self._need_aux:
            while True:
                status = self.status
                if status == SessionStatus.TRANSFERRED:
                    return (
                        self._failed_wait_result()
                        if self.has_failed()
                        else self._completed_wait_result()
                    )
                elif status in (SessionStatus.ERROR, SessionStatus.CANCELLED):
                    return self._failed_wait_result()
                if not blocking:
                    return None  # KV done, aux still in flight; re-poll next cycle
                time.sleep(0.001)
        return self._failed_wait_result() if self.has_failed() else self._completed_wait_result()

    def close(self) -> bool:
        if self._enforce_physical_ownership:
            with self.lock:
                if self._closed:
                    return True
                retirement = getattr(self, "_retirement", None)
                if retirement is not None and retirement.controller.shutdown_requested:
                    # Publication also holds this session lock. Only unsealed
                    # owners can be cancelled here; a reserved send remains live
                    # even before its network callback has actually started.
                    cancelled = [task for task in self._kv_tasks if task.cancel_unpublished()]
                    aux_cancelled = (
                        self._aux_physical_owner is not None
                        and self._aux_physical_owner.cancel_unpublished()
                    )
                    if cancelled or aux_cancelled:
                        self._logical_outcomes.cancel(by_peer=False)
                        for task in cancelled:
                            task.fail(RuntimeError("receiver shutdown before publication"))
                if not self.resources_drained():
                    return False
                if retirement is not None and not retirement.close():
                    return False
                self._closed = True
        else:
            with self.lock:
                if getattr(self, "_closed", False):
                    return True
                if self.status != SessionStatus.TRANSFERRED and (
                    self._bounce_writers_pending()
                    or self._terminal_aux_awaits_writers()
                    or (
                        self._terminal_status == SessionStatus.CANCELLED
                        and not self.resources_drained()
                    )
                ):
                    return False
                tracker = (
                    self._receiver._sleep_tracker if isinstance(self._receiver, Receiver) else None
                )
                pending = self._track_unproven_writers(tracker) if tracker is not None else ()
                self._closed = True
            if tracker is not None and pending:
                endpoints = (
                    {self._sleep_sender_info[1][rank] for _, rank in pending}
                    if self._sleep_sender_info
                    else self._sender_endpoints
                )
                unsent = endpoints - self._cancelled_sender_endpoints
                if unsent:
                    sent = self._receiver.send_cancel_to_senders(
                        self.disagg_request_id, unsent, nonblocking=True
                    )
                    tracker.defer_unsent(pending, unsent - sent)
        if self._aux_buffer is not None and self.aux_slot is not None:
            if getattr(self, "_aux_slot_quarantined", False):
                # The receive retires without a silent writer's auxiliary result, but
                # that writer may still admit its write before observing cancellation.
                # The slot is never reused, so a late write
                # cannot corrupt another request; it stays allocated until restart.
                logger.warning(
                    f"RxSession {self.disagg_request_id}: quarantining auxiliary slot "
                    f"{self.aux_slot} that a silent writer may still write"
                )
            else:
                self._aux_buffer.free_slot(self.aux_slot)
            self.aux_slot = None
        # Unregister from Receiver; keep fields alive for in-flight listener messages.
        if self._receiver is not None:
            self._receiver.clear_session(self.disagg_request_id)
        return True

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc, _tb):
        if not self.close():
            logger.warning(
                f"RxSession {self.disagg_request_id} refused close while resources remain active"
            )

    def __del__(self):
        try:
            if not self.close():
                logger.warning(
                    f"RxSession {self.disagg_request_id} refused destructor close while "
                    "resources remain active"
                )
        except Exception as e:
            logger.warning(f"RxSession.__del__: exception during close: {e}")


class RankInfoServer:
    def __init__(
        self,
        rank_info: RankInfo,
        addr: Optional[str] = None,
        port: Optional[int] = None,
        rank_info_auth_key: Optional[bytes] = None,
    ):
        self._rank_info = rank_info
        self._rank_info_auth_key = _validate_rank_info_auth_key(rank_info_auth_key)
        self._rank_info_auth_challenges: OrderedDict[bytes, tuple[bytes, float]] = OrderedDict()
        self._shutdown = False  # must be set before _start_listener() so __del__ is safe
        if addr is None and port is None:
            endpoint = f"tcp://{get_local_ip()}:*"
        else:
            endpoint = f"tcp://{addr}:{port}"
        self._messenger = ZMQMessenger(mode="ROUTER", endpoint=endpoint)
        if self._rank_info_auth_key is None:
            logger.warning(
                "Native RankInfo authentication is disabled: internal_request_auth_key is not "
                "configured, so REQUEST_INSTANCE_INFO returns transfer metadata without authentication"
            )
        self._start_listener()

    @property
    def endpoint(self) -> str:
        return self._messenger.endpoint

    def shutdown(self):
        if self._shutdown:
            return
        self._shutdown = True
        logger.debug("RankInfoServer.shutdown() called")
        self._messenger.stop()

    def _start_listener(self):
        def handle_message(messages: list[bytes]) -> bool:
            send_id = messages[0]
            msg = messages[1:]
            match msg[0]:
                case MessageType.TERMINATION:
                    return False
                case MessageType.REQUEST_INSTANCE_INFO:
                    try:
                        self._handle_rank_info_request(send_id, msg)
                    except Exception as e:
                        logger.error(f"RankInfoServer: error handling REQUEST_INSTANCE_INFO: {e}")
                case _:
                    logger.error(f"Instance info server received unknown message type: {msg[0]}")
            return True

        self._messenger.start_listener(handle_message)

    def _handle_rank_info_request(self, send_id: bytes, message: list[bytes]):
        if self._rank_info_auth_key is None:
            response = (
                self._rank_info.to_bytes()
                if len(message) == 1
                else MessageType.AUTHENTICATION_ERROR
            )
            self._messenger.send([send_id, response])
            return

        now = time.monotonic()
        # Entries stay in creation order; repeated requests do not extend their lifetime.
        while self._rank_info_auth_challenges:
            _, expires_at = next(iter(self._rank_info_auth_challenges.values()))
            if expires_at > now:
                break
            self._rank_info_auth_challenges.popitem(last=False)

        if len(message) == 1:
            pending = self._rank_info_auth_challenges.get(send_id)
            if pending is None:
                if len(self._rank_info_auth_challenges) >= _RANK_INFO_CHALLENGE_CACHE_SIZE:
                    self._messenger.send([send_id, MessageType.AUTHENTICATION_ERROR])
                    return
                pending = (
                    secrets.token_bytes(_RANK_INFO_NONCE_BYTES),
                    now + _RANK_INFO_CHALLENGE_TTL_S,
                )
                self._rank_info_auth_challenges[send_id] = pending
            self._messenger.send([send_id, MessageType.AUTHENTICATION_CHALLENGE, pending[0]])
            return

        pending = self._rank_info_auth_challenges.pop(send_id, None)
        if len(message) != 3:
            self._messenger.send([send_id, MessageType.AUTHENTICATION_ERROR])
            return

        nonce, provided_tag = message[1:]
        expected_nonce = pending[0] if pending is not None else b""
        authenticated = (
            len(nonce) == _RANK_INFO_NONCE_BYTES
            and len(provided_tag) == _RANK_INFO_AUTH_TAG_BYTES
            and hmac.compare_digest(nonce, expected_nonce or b"")
            and hmac.compare_digest(
                provided_tag,
                _rank_info_auth_tag(self._rank_info_auth_key, self.endpoint, nonce),
            )
        )
        if not authenticated:
            self._messenger.send([send_id, MessageType.AUTHENTICATION_ERROR])
            return
        self._messenger.send([send_id, self._rank_info.to_bytes()])

    def __del__(self):
        try:
            self.shutdown()
        except Exception as e:
            logger.warning(f"RankInfoServer.__del__: exception during shutdown: {e}")

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb):
        self.shutdown()


def _nixl_backend() -> str:
    normalize = getattr(NixlTransferAgent, "normalize_backend", None)
    raw_backend = os.environ.get("TRTLLM_NIXL_KVCACHE_BACKEND", "UCX")
    return normalize(raw_backend) if normalize is not None else "UCX"


def _nixl_num_threads() -> int:
    return int(os.environ.get("TRTLLM_NIXL_NUM_THREADS", "8"))


def validate_kv_sleep_progress() -> None:
    if not _ucx_peer_refresh_supported() or use_pure_python_transfer_agent():
        raise ValueError("enable_kv_sleep requires the C++ NIXL agent with UCX")
    if _nixl_num_threads() != 0:
        raise ValueError("enable_kv_sleep requires TRTLLM_NIXL_NUM_THREADS=0 on all peers")
    # NIXL gives environment overrides priority over the agent's engine_config.
    if os.environ.get("UCX_RCACHE_ENABLE", "n").lower() not in ("n", "no", "off", "0"):
        raise ValueError("enable_kv_sleep requires UCX_RCACHE_ENABLE unset or disabled")


def _create_nixl_agent(
    name: str,
    rank: int,
    world_size: int,
    agent_buffer_size_mb: int = 0,
    agent_bounce_params: Optional[Dict[str, str]] = None,
    progress_thread_delay_us: Optional[int] = None,
    num_workers: Optional[int] = None,
    enable_numa_affinity: bool = False,
    num_threads: int | None = None,
    enable_kv_sleep: bool = False,
) -> NixlTransferAgent:
    backend = _nixl_backend()
    if num_threads is None:
        num_threads = _nixl_num_threads()
    if progress_thread_delay_us is None:
        effective_delay_us = 0 if backend == "LIBFABRIC" else 2000
    else:
        effective_delay_us = progress_thread_delay_us
        if backend == "LIBFABRIC" and effective_delay_us > 0:
            logger.warning(
                f"nixl_progress_thread_delay_us={effective_delay_us} on LIBFABRIC sleeps for "
                f"{effective_delay_us} us on each idle progress-thread pass, which can add "
                "transfer latency; consider setting it to 0 or None on LIBFABRIC/EFA."
            )
    resolved_num_workers = num_workers
    if num_workers is not None and backend == "UCX" and num_threads > 0:
        # CacheTransceiverConfig.nixl_num_workers specifies shared UCX workers; add num_threads
        # dedicated workers so NIXL UCX's nixlUcxEngine builds the requested shared worker count.
        resolved_num_workers = num_threads + num_workers
    kwargs = {}
    if enable_kv_sleep:
        kwargs["engine_config"] = "RCACHE_ENABLE=n"
        kwargs["enable_kv_sleep"] = True
    if "TRTLLM_NIXL_SPLIT_BATCH_SIZE" in os.environ:
        kwargs["split_batch_size"] = int(os.environ["TRTLLM_NIXL_SPLIT_BATCH_SIZE"])
    return NixlTransferAgent(
        name,
        True,
        num_threads=num_threads,
        rank=rank,
        world_size=world_size,
        agent_buffer_size_mb=agent_buffer_size_mb,
        agent_bounce_params=agent_bounce_params,
        progress_thread_delay_us=effective_delay_us,
        num_workers=resolved_num_workers,
        enable_numa_affinity=enable_numa_affinity,
        **kwargs,
    )


def _make_aux_buffer(
    kvm: KVCacheManagerV2, max_slots: int, max_draft_len: Optional[int] = None
) -> Optional[AuxBuffer]:
    if max_slots <= 0:
        return None
    if max_draft_len is None:
        max_draft_len = max(0, int(getattr(kvm, "max_draft_len", 0)))
    return AuxBuffer(
        max_slot_num=max_slots,
        beam_width=max(1, int(getattr(kvm, "max_beam_width", 1))),
        max_draft_len=max_draft_len,
        device="cpu",
    )


@dataclass
class TransferWorkerConfig:
    kv_cache_manager: KVCacheManagerV2
    device_id: int
    instance_name: str
    max_concurrent_sessions: int = 0
    max_draft_len: Optional[int] = None
    tx_timeout_s: Optional[float] = None
    rx_timeout_s: Optional[float] = None
    tx_overall_timeout_s: Optional[float] = None
    enforce_physical_ownership: bool = False
    context_first_ownership: bool = False
    # Internal activation gate: only the qualified containment policy supplies it.
    quiescence_fatal_callback: Optional[Callable[[QuiescenceFatalEvent], None]] = None
    # C++ transfer-agent bounce buffer size in MiB
    # (CacheTransceiverConfig.kv_cache_bounce_size_mb); 0 disables it.
    agent_buffer_size_mb: int = 0
    # Expert bounce knobs (TRTLLM_NIXL_BOUNCE_* names without the prefix and the
    # trailing _BYTES, lowercased); dict > env > default. Ignored when
    # agent_buffer_size_mb == 0.
    agent_bounce_params: Optional[Dict[str, str]] = None
    # NIXL progress thread event-wait delay in microseconds (None = 2000 on UCX, 0 on LIBFABRIC).
    agent_progress_thread_delay_us: Optional[int] = None
    # Number of shared UCX workers for the C++ NIXL agent (None = env / backend default).
    agent_num_workers: Optional[int] = None
    # Pin NIXL agent/backend initialization to the active GPU's local host NUMA node (only applied
    # when worker-level TLLM_NUMA_AWARE_WORKER_AFFINITY is opted out, e.g. =0).
    agent_enable_numa_affinity: bool = False
    rank_info_auth_key: Optional[bytes] = field(default=None, repr=False)
    recovery_fatal_callback: Optional[Callable[[QuiescenceFatalEvent], None]] = None
    enable_kv_sleep: bool = False
    track_profile_writers: bool = False
    agent_num_threads: int = field(default_factory=_nixl_num_threads, init=False)

    def __post_init__(self) -> None:
        if self.enable_kv_sleep:
            validate_kv_sleep_progress()


class TransferWorker:
    prefilling_rids: set[int] | None = None
    is_queued: Callable[[int], bool] | None = None

    def __init__(self, config: TransferWorkerConfig):
        self._shutdown_prepared = False
        self._config = config
        self._retirement_watchdog = None
        if config.quiescence_fatal_callback is not None:
            if not (config.enforce_physical_ownership or config.context_first_ownership):
                raise ValueError("deadline retirement requires physical ownership")
            for timeout in (config.tx_overall_timeout_s, config.rx_timeout_s):
                if timeout is None or not math.isfinite(timeout) or timeout <= 0:
                    raise ValueError(
                        "deadline retirement requires finite positive transfer timeouts"
                    )
            self._retirement_watchdog = RetirementWatchdog(self._on_quiescence_fatal)
        self._rank_info_auth_key = _validate_rank_info_auth_key(config.rank_info_auth_key)
        kvm = config.kv_cache_manager
        self._aux_buffer = _make_aux_buffer(
            kvm, config.max_concurrent_sessions, config.max_draft_len
        )
        self._rank_info = RankInfo.from_kv_cache_manager(
            config.instance_name,
            kvm,
            config.device_id,
            self._aux_buffer.meta if self._aux_buffer is not None else None,
        )
        self._rank_info.context_first_ownership = config.context_first_ownership
        self.kv_sleep_enabled = config.enable_kv_sleep
        if self.kv_sleep_enabled and fabric_writer.fabric_write_enabled():
            fabric_writer.refuse("KV sleep is enabled")
        fabric_writer.note_worker_init()
        self._setup_peer_infrastructure(kvm)
        self._setup_transfer_engine()
        if self._retirement_watchdog is not None:
            self._retirement_watchdog.start()
        if disagg_diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
            with disagg_diagnostics.suppress_diagnostic_errors():
                disagg_diagnostics.emit_event(
                    "diagnostic_profile",
                    side="runtime",
                    request_id=None,
                    rank_info=self._rank_info,
                    profile="native_v1",
                )

    def _on_quiescence_fatal(self, event: QuiescenceFatalEvent) -> None:
        """Forward fatal evidence while rooting all worker-owned resources.

        Args:
            event: Immutable physical-retirement failure; never authorizes resource release.
        """
        callback = self._config.quiescence_fatal_callback
        assert callback is not None
        callback(event)

    @property
    def agent_available(self) -> bool:
        """Whether new direct sends and receive publications may use the agent."""
        sender = getattr(self, "_sender", None)
        return sender is None or not (
            getattr(sender, "_agent_failed", False) is True
            or getattr(sender, "_shutdown_requested", False) is True
        )

    def _require_no_fabric_export(
        self, refusal: type[Exception] = RuntimeError, *, latch: bool = True
    ) -> None:
        """Refuse KV sleep if this rank's KV pools were exported for peer fabric imports."""
        receiver = self._receiver
        with receiver._fabric_export_lock:
            if receiver._registrar.self_rank_info.fabric_export:
                raise refusal("KV sleep refused while peers may hold imported KV fabric mappings")
            if latch:
                receiver._fabric_export_done = True

    def check_sleep_peers(self) -> None:
        with self._receiver._sessions_lock:
            self._receiver.require_shared_progress_locked()

    def has_pending_sleep_work(self) -> bool:
        tracker = self._receiver._sleep_tracker
        if tracker:
            self._receiver._drain_writer_rejections()
            tracker.progress_drain(self._receiver)
        return bool(tracker)

    def prepare_sleep(self) -> None:
        """Fence new peer publications under the same lock as REQUEST_DATA admission."""
        tracker = self._receiver._sleep_tracker
        if tracker is None:
            raise RuntimeError("KV sleep was not enabled for this transfer worker")
        tracker.check_overflow()
        self._receiver.reap_dealers(force=True)
        with self._receiver._sessions_lock:
            peers = self._receiver._sender_ep_instance_map.values()
            fanout = max((len(peer.sender_endpoints) for peer in peers), default=0)
        if error := kv_refresh_fd_error(fanout):
            raise RuntimeError(error)
        self._require_no_fabric_export(latch=False)
        if tracker:
            tracker.retry(self._receiver, force=True)
        self.fence_transfers(for_sleep=True)

    def fence_transfers(self, *, for_sleep: bool, timeout: float = _SLEEP_DRAIN_TIMEOUT_S) -> None:
        """Close both directions and retire queued writes before changing KV ownership."""
        tracker = self._receiver._sleep_tracker
        sender = self._sender
        with sender._loaded_remote_agents_lock, sender._sessions_lock:
            if (
                sender._shutdown_requested
                or sender._agent_failed
                or sender._ownership_poisoned is not None
                or sender._sessions
                or sender._pending_session_quiescence
            ):
                raise RuntimeError("KV transfer worker has unretired sends or peer publications")
        deadline = time.monotonic() + min(timeout, _SLEEP_DRAIN_TIMEOUT_S)
        try:
            if for_sleep and tracker:
                tracker.wait_for_retirement(self._receiver, deadline)
                self._receiver.reap_dealers(force=True)
            with self._receiver._sessions_lock:
                if tracker:
                    raise RuntimeError("KV writer retirement unconfirmed during transfer drain")
                if getattr(self._receiver, "_registrations", None):
                    raise RuntimeError("KV transfer worker has unretired rank registrations")
                if for_sleep:
                    self._receiver.require_shared_progress_locked()
                if self._receiver._sessions or self._receiver._ownership_poisoned is not None:
                    raise RuntimeError("KV transfer worker has unretired receives")
                self._receiver._sleep_fenced = True
            if self._retirement_watchdog is not None:
                self._retirement_watchdog.require_retired()
            if for_sleep:
                self._require_no_fabric_export(latch=True)
            with sender._loaded_remote_agents_lock, sender._sessions_lock:
                if (
                    sender._shutdown_requested
                    or sender._agent_failed
                    or sender._ownership_poisoned is not None
                    or sender._sessions
                    or sender._pending_session_quiescence
                ):
                    raise RuntimeError(
                        "KV transfer worker has unretired sends or peer publications"
                    )
                sender._sleep_fenced = True
            # Legacy sessions can leave a descriptor on a sender FIFO after the
            # executor retires the request. Every earlier submission must finish.
            barriers = []
            for task_queue in sender._send_task_queues:
                barrier = threading.Event()
                task_queue.put(barrier)
                barriers.append(barrier)
            if not all(barrier.wait(max(0.0, deadline - time.monotonic())) for barrier in barriers):
                raise RuntimeError("KV transfer workers did not drain before transition")
            if (
                any(sender._pending_settlements)
                or sender._unreleased_statuses
                or sender._agent_failed
            ):
                raise RuntimeError("KV transfer worker has unretired transfer handles")
        except BaseException:
            self.resume_transfers()
            raise

    def resume_transfers(self) -> None:
        """Open admission after a prepare rollback or a successful wake."""
        with self._sender._sessions_lock:
            self._sender._sleep_fenced = False
        with self._receiver._sessions_lock:
            self._receiver._sleep_fenced = False

    def stop_for_sleep(self) -> None:
        """Keep the control sockets live to reject new work and answer late cancellations."""
        from tensorrt_llm.runtime.kv_cache_manager_v2 import ResourceBusyError

        self._require_no_fabric_export(ResourceBusyError)
        if not self._sender._sleep_fenced or not self._receiver._sleep_fenced:
            raise RuntimeError("KV sleep requires a prepared transfer worker")
        # Wait out registrations that passed the fence before checking for agent recovery.
        with self._sender._loaded_remote_agents_lock:
            if self._sender._unreleased_statuses or self._sender._agent_failed:
                raise ResourceBusyError("KV sleep refused with unreleased transfer handles")

        # PREPARE can still be rolled back by another rank. Only retire
        # unclaimed destinations once the group commits to releasing KV.
        sender = self._sender
        retired_unused_infos: list[RecvReqInfo] = []
        with sender._sessions_lock, sender._peer_requests_lock:
            now = time.monotonic()
            for rid, req_info_map in sender._peer_requests.items():
                if rid not in sender._retired_rids:
                    sender._fence_unused_publication_locked(rid, now)
                    retired_unused_infos.extend(req_info_map.values())
            sender._peer_requests.clear()
            sender._peer_requests_timestamps.clear()
        for info in retired_unused_infos:
            terminal_unclaimed = Sender._unclaimed_is_terminal(sender, info)
            if info.wants_no_submission_result or info.sleep_aware:
                sender._send_no_submission(info, terminal=terminal_unclaimed)
            elif terminal_unclaimed:
                logger.warning(
                    f"stop_for_sleep: failing unclaimed KV transfer request "
                    f"rid={info.unique_rid} from receiver {info.instance_name} "
                    f"rank {info.instance_rank} before sleep"
                )
                sender._send_failed_result_to_receiver(
                    info,
                    include_aux=Sender._failure_includes_aux(info),
                    defer_to_worker=True,
                )

    def release_after_kv_unmap(self) -> None:
        """Drop only KV registrations. The agent, auxiliary buffers and listeners stay live."""
        sender = self._sender
        with sender._loaded_remote_agents_lock, sender._agent_operation_gate.metadata():
            if not sender._sleep_fenced or not self._receiver._sleep_fenced:
                raise RuntimeError("KV unmap requires a fenced transfer worker")
            # The hot page table includes sparse DRAM pools remapped with the GPU
            # tier. The retained cold HOST tier is not in this registration set.
            while self._kv_registrations:
                desc = self._kv_registrations[-1]
                self._agent.deregister_memory(desc)
                self._registered_mem.remove(desc)
                self._kv_registrations.pop()

    def _restore_kv_registrations(self) -> None:
        sender = self._sender
        receiver = self._receiver
        with sender._loaded_remote_agents_lock, sender._agent_operation_gate.metadata():
            if not sender._sleep_fenced or not receiver._sleep_fenced or self._kv_registrations:
                raise RuntimeError("KV registration requires a parked transfer worker")
            self._register_kv_cache()
            # The virtual addresses and peer topology are stable. Only the remote
            # keys for writes into our restored pools may have changed.
            with receiver._sessions_lock:
                self._rank_info.transfer_engine_info = bytes(self._agent.get_local_agent_desc())
                receiver._kv_binding_version += 1
                receiver._refresh_registrations = set(receiver._sender_ep_instance_map)

    def restore_kv_registrations(self, *, deadline: float | None = None) -> None:
        if deadline is None and self._config.rx_timeout_s is not None:
            deadline = time.monotonic() + self._config.rx_timeout_s
        register_with_deadline(
            self._restore_kv_registrations, self._config.device_id, deadline=deadline
        )

    def request_shutdown(self) -> None:
        """Close admission and start drain before any potentially blocking teardown."""
        sender = getattr(self, "_sender", None)
        if sender is not None:
            if getattr(sender, "_recover_agent", None) is not None:
                with sender._admission_lock:
                    sender._shutdown_requested = True
                if sender._agent_failed:
                    sender._recover_agent(sender._agent_generation)
        watchdog = getattr(self, "_retirement_watchdog", None)
        if watchdog is not None:
            watchdog.request_shutdown()

    def change_attention_layout(self, adp: bool, epoch: int) -> str | None:
        """Change only logical CSA2 ownership. Keep agent, page table and registrations."""
        sender, receiver = self._sender, self._receiver
        previous = self._rank_info_server
        with sender._loaded_remote_agents_lock, sender._agent_operation_gate.metadata():
            with receiver._sessions_lock:
                if (
                    receiver._sessions
                    or receiver._registrations
                    or sender._sessions
                    or sender._pending_session_quiescence
                    or sender._unreleased_statuses
                    or sender._agent_failed
                ):
                    raise RuntimeError("Native transfer worker has not drained")
                old = self._rank_info
                if old.attention is None or epoch <= old.layout_epoch:
                    raise ValueError("Invalid attention layout epoch")
                info = replace(
                    old,
                    attention=replace(old.attention, enable_attention_dp=adp),
                    dp_size=old.tp_size if adp else 1,
                    dp_rank=old.tp_rank if adp else 0,
                    layout_epoch=epoch,
                )
                # Receivers cache by discovery endpoint. Rotate that small server
                # so a future context request always triggers a fresh handshake.
                if previous is not None:
                    self._rank_info_server = RankInfoServer(
                        info, rank_info_auth_key=self._rank_info_auth_key
                    )
                self._rank_info = info
                self._peer_registrar.change_local_layout(info)
                receiver._sender_ep_instance_map.clear()
                receiver._refresh_registrations.clear()
                if receiver._sleep_tracker is not None:
                    receiver._reap_at = 0.0
        if previous is not None:
            previous.shutdown()
        return self.rank_info_server_endpoint

    def populate_instance_and_rank_info(self, endpoints: list[str], layer_num_per_pp: list[int]):
        assert self._rank_info is not None
        self._rank_info.sender_endpoints = endpoints
        self._rank_info.layer_num_per_pp = layer_num_per_pp

    def create_tx_session(self, request: LlmRequest) -> TxSession:
        params = request.py_disaggregated_params
        assert params is not None
        return TxSession(
            request_id=request.py_request_id,
            params=params,
            sender=self._sender,
            aux_buffer=self._aux_buffer,
            timeout_s=self._config.tx_timeout_s,
            prompt_len=request.prompt_len,
            overall_timeout_s=self._config.tx_overall_timeout_s,
            retirement_watchdog=getattr(self, "_retirement_watchdog", None),
            prompt_embeds_digest=(
                prompt_embeds_transfer_identity(request.py_prompt_embeds)
                if params.schedule_style == DisaggScheduleStyle.GENERATION_FIRST
                else None
            ),
        )

    def create_receive_retirement(self, request_id: int) -> RetirementDeadline:
        """Track an unpublished destination's local access during cancellation.

        Args:
            request_id: Executor-local identity of the retained destination.

        Returns:
            A fresh owner using the configured receive grace and containment
            watchdog. Its caller starts grace with retain_unproven at cancellation;
            this does not reuse or extend an existing session's deadline.

        Raises:
            RuntimeError: Physical retirement enforcement is not configured.
        """
        if self._retirement_watchdog is None:
            raise RuntimeError("receive retirement requires an ownership watchdog")
        return self._retirement_watchdog.create_owner(
            request_id, "receive", self._config.rx_timeout_s
        )

    def set_require_admitted_route(self, required: bool) -> None:
        """Only synchronized generation ranks vote on a route before dispatch."""
        self._receiver.require_admitted_route = required

    def prepare_rank_info(self, request: LlmRequest) -> None:
        """Authenticate and cache the context peer without publishing receive buffers."""
        self._receiver._get_sender_info(request.py_disaggregated_params)

    def begin_rank_info(self, request: LlmRequest) -> RankInfoRegistration | None:
        """Acquire the registration to poll and release before receive publication."""
        return self._receiver.begin_rank_info(request.py_disaggregated_params)

    def drain_rank_info_replies(self) -> None:
        self._receiver.drain_rank_info_replies()

    def fail_receive_retirement(self, request_id: int, reason: str) -> None:
        """Contain a retained receive that cannot enroll in physical ownership.

        Args:
            request_id: Exact destination request retained by the transceiver.
            reason: Description of the failed ownership handoff.
        """
        assert self._retirement_watchdog is not None
        self._retirement_watchdog.fail_closed(request_id, "receive", reason)

    def create_rx_session(self, request: LlmRequest) -> RxSession:
        params = request.py_disaggregated_params
        assert params is not None
        return RxSession(
            request_id=request.py_request_id,
            params=params,
            receiver=self._receiver,
            aux_buffer=self._aux_buffer,
            timeout_s=self._config.rx_timeout_s,
            prompt_len=request.prompt_len,
            retirement_watchdog=getattr(self, "_retirement_watchdog", None),
            prompt_embeds_digest=(
                prompt_embeds_transfer_identity(request.py_prompt_embeds)
                if params.schedule_style == DisaggScheduleStyle.GENERATION_FIRST
                else None
            ),
        )

    def has_all_peer_req_infos_for_send(self, unique_rid: int) -> bool:
        return self._sender.has_all_peer_req_infos(unique_rid)

    def sweep_stale_req_infos(self) -> None:
        """Avoid locking or scanning on executor polls between publication sweeps."""
        sender = self._sender
        if not (
            sender._peer_requests_timestamps
            or sender._retired_rids
            or sender._routed_cancels
            or sender._expired_publication_fences
            or sender._expired_bounce_requests
            or sender._extended_deadlines
        ):
            return
        now = time.monotonic()
        if now < getattr(self, "_next_idle_req_sweep", 0.0):
            return
        self._next_idle_req_sweep = now + min(1.0, sender._STALE_REQ_INFO_TTL_S)
        sender.sweep_stale_req_infos(self.prefilling_rids, self.is_queued)

    def _setup_peer_infrastructure(self, kvm: KVCacheManagerV2):
        self._rank_info_server = (
            RankInfoServer(self._rank_info, rank_info_auth_key=self._rank_info_auth_key)
            if kvm.mapping.rank == 0
            else None
        )
        self._kv_extractor = KVRegionExtractorV1(kvm)
        self._peer_registrar = PeerRegistrar(
            self._rank_info,
            self._kv_extractor,
            requires_embedded_dspark_kv_match=getattr(
                type(kvm), "requires_embedded_dspark_kv_match", False
            ),
        )

    def _new_agent(self):
        mapping = self._config.kv_cache_manager.mapping
        effective_enable_numa = False
        if self._config.agent_enable_numa_affinity:
            worker_affinity = os.environ.get("TLLM_NUMA_AWARE_WORKER_AFFINITY")
            if worker_affinity in (None, "1"):
                logger.warning_once(
                    "enable_nixl_numa_affinity=True has no effect while worker NUMA affinity "
                    "is active (TLLM_NUMA_AWARE_WORKER_AFFINITY is unset or '1'); set "
                    "TLLM_NUMA_AWARE_WORKER_AFFINITY=0 to apply NIXL-only NUMA pinning.",
                    key="nixl_numa_affinity_worker_policy_active",
                )
            else:
                effective_enable_numa = True
        return _create_nixl_agent(
            self._rank_info.instance_name + str(self._rank_info.instance_rank),
            rank=mapping.rank,
            world_size=mapping.world_size,
            agent_buffer_size_mb=self._config.agent_buffer_size_mb,
            agent_bounce_params=self._config.agent_bounce_params,
            progress_thread_delay_us=self._config.agent_progress_thread_delay_us,
            num_workers=self._config.agent_num_workers,
            enable_numa_affinity=effective_enable_numa,
            num_threads=self._config.agent_num_threads,
            enable_kv_sleep=self._config.enable_kv_sleep,
        )

    def _setup_transfer_engine(self):
        torch.cuda.set_device(self._config.device_id)
        CUASSERT(cudart.cudaSetDevice(self._config.device_id))
        self._agent = self._new_agent()
        # The pure-Python agent has no bounce_enabled attribute and already warns on its own.
        if (
            self._config.agent_buffer_size_mb > 0
            and hasattr(self._agent, "bounce_enabled")
            and not self._agent.bounce_enabled
        ):
            logger.warning(
                "TransferWorker: the transfer-agent bounce buffer was requested "
                f"(kv_cache_bounce_size_mb={self._config.agent_buffer_size_mb}) but is "
                f"inactive on agent {self._agent.name} (init failed); standard "
                "per-descriptor NIXL transfers are in use."
            )
        self._registered_mem: list = []
        self._kv_registrations: list[RegMemoryDescs] = []
        try:
            self._register_kv_cache()
            if self._aux_buffer is not None:
                self._register_aux_buffer()
            self._sender = Sender(
                self._peer_registrar,
                self._agent,
                enforce_physical_ownership=self._config.enforce_physical_ownership,
                retirement_watchdog=self._retirement_watchdog,
                context_first_ownership=self._config.context_first_ownership,
                rank_info_auth_key=self._rank_info_auth_key,
            )
            self._sender._shared_ucx_progress = self._config.agent_num_threads == 0
            self._sender._publication_timeout_s = self._config.tx_overall_timeout_s or 0.0
            self._receiver = Receiver(
                self._peer_registrar,
                self._agent,
                enforce_physical_ownership=self._config.enforce_physical_ownership,
                retirement_watchdog=self._retirement_watchdog,
                context_first_ownership=self._config.context_first_ownership,
                rank_info_auth_key=self._rank_info_auth_key,
                rank_info_timeout_s=self._config.rx_timeout_s or _FALLBACK_TX_OVERALL_TIMEOUT_S,
            )
            if self.kv_sleep_enabled or self._config.track_profile_writers:
                self._peer_registrar.registration_owners = (
                    self._config.kv_cache_manager,
                    self._aux_buffer,
                )
                self._receiver._sleep_tracker = SleepWriterTracker()
                self._receiver._check_sleep_progress = self.kv_sleep_enabled
            self._rank_info.transfer_engine_info = bytes(self._agent.get_local_agent_desc())
            self._rank_info.self_endpoint = self._receiver.endpoint
            self._agent_recovery_lock = threading.Lock()
            self._agent_recovery_stop = threading.Event()
            self._agent_recovery_thread: Optional[threading.Thread] = None
            if agent_recovery_supported(
                self._config.enforce_physical_ownership,
                self._config.context_first_ownership,
                self._config.agent_buffer_size_mb,
            ):
                if (
                    getattr(self._agent, "supports_handle_retirement", False)
                    and self._config.recovery_fatal_callback is not None
                ):
                    fatal_callback = self._config.recovery_fatal_callback
                    if getattr(fatal_callback, "__self__", None) is not None:
                        weak_fatal = weakref.WeakMethod(fatal_callback)
                        fatal_comm = getattr(fatal_callback.__self__, "_retirement_mpi_comm", None)

                        def fatal(event: QuiescenceFatalEvent) -> None:
                            callback = weak_fatal()
                            if callback is None:
                                from tensorrt_llm._torch.pyexecutor.hang_detector import (
                                    propagate_hard_kill,
                                )

                                logger.critical("NIXL recovery owner disappeared before retirement")
                                propagate_hard_kill(diagnostics=False, communicator=fatal_comm)
                                raise SystemExit("NIXL retirement owner unavailable")
                            callback(event)

                        self._sender._recovery_fatal_callback = fatal
                    else:
                        self._sender._recovery_fatal_callback = fatal_callback
                    timeout_s = self._config.tx_overall_timeout_s
                    self._sender._retirement_timeout_s = (
                        timeout_s
                        if timeout_s is not None and timeout_s > 0
                        else _FALLBACK_TX_OVERALL_TIMEOUT_S
                    )
                    callback = weakref.WeakMethod(self._request_agent_recovery)

                    def request_recovery(generation: int) -> None:
                        recover = callback()
                        if recover is not None:
                            recover(generation)

                    self._sender._recover_agent = request_recovery
                    receiver_ref = weakref.ref(self._receiver)

                    def fence_unless_receiving(fence: Callable[[], None]) -> bool:
                        receiver = receiver_ref()
                        if receiver is None:
                            fence()
                            return True
                        return receiver.run_without_live_sessions(fence)

                    self._sender._fence_unless_receiving = fence_unless_receiving
                    self._receiver._recovery_sender = weakref.ref(self._sender)
                else:
                    logger.warning(
                        "NIXL agent recovery requires rebuilt request-release bindings"
                        if not getattr(self._agent, "supports_handle_retirement", False)
                        else "NIXL agent recovery unavailable without an executor fatal handler"
                    )
        except Exception:
            # shutdown()'s getattr guards handle whichever attrs got set before the failure.
            try:
                self.shutdown()
            except Exception as e:
                logger.warning(f"TransferWorker init-failure cleanup: {e}")
            raise

    def _request_agent_recovery(self, failed_generation: int) -> None:
        """Coalesce worker failures into one background recovery attempt."""
        with self._agent_recovery_lock:
            if self._agent_recovery_stop.is_set():
                return
            if (
                failed_generation != self._sender._agent_generation
                or not self._sender._agent_failed
            ):
                return
            if self._agent_recovery_thread is not None and self._agent_recovery_thread.is_alive():
                return

            def recover() -> None:
                generation = self._sender._agent_generation
                started_at = time.monotonic()
                while not self._agent_recovery_stop.is_set():
                    try:
                        torch.cuda.set_device(self._config.device_id)
                        CUASSERT(cudart.cudaSetDevice(self._config.device_id))
                        self._recover_transfer_agent(
                            self._sender._agent_generation,
                            deadline=started_at + self._sender._retirement_timeout_s,
                        )
                    except Exception as error:
                        logger.error(f"NIXL recovery setup failed: {error}")
                    with self._agent_recovery_lock:
                        if not self._sender._agent_failed or (
                            self._sender._shutdown_requested and self._agent is None
                        ):
                            self._agent_recovery_thread = None
                            return
                        if generation != self._sender._agent_generation:
                            generation = self._sender._agent_generation
                            started_at = time.monotonic()
                    remaining = self._sender._retirement_timeout_s - (time.monotonic() - started_at)
                    if remaining <= 0:
                        self._sender._fail_agent_recovery(
                            self._sender._agent_generation, -1, started_at
                        )
                        return
                    self._agent_recovery_stop.wait(min(1.0, remaining))

            self._agent_recovery_thread = threading.Thread(
                target=recover, name="nixl-agent-recovery", daemon=True
            )
            self._agent_recovery_thread.start()

    def _recover_transfer_agent(
        self, failed_generation: int, *, deadline: Optional[float] = None
    ) -> bool:
        """Rebuild a drained send agent without replacing the model or sockets.

        All send handles are inside the sender's reader gate. Its writer gate
        and the receiver session lock exclude both local sends and new receive
        publications during reset. An active receive defers reset until its
        published destinations are no longer in use.
        """

        def check_deadline() -> None:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("NIXL agent reconstruction exceeded its retirement deadline")

        sender, receiver = self._sender, self._receiver
        # Match registration's lock order: descriptor lock, then writer gate.
        with sender._loaded_remote_agents_lock, sender._agent_operation_gate.metadata():
            if failed_generation != sender._agent_generation or not sender._agent_failed:
                return True
            if sender._sleep_fenced:
                return False
            pending = []
            active = False
            for status, task, peer_rank, retired in sender._unreleased_statuses:
                succeeded = False
                try:
                    if status.in_progress:
                        succeeded = status.wait(timeout_ms=0) is True
                    released = not status.in_progress and status.release()
                except RuntimeError:
                    released = False
                if released:
                    fenced_probe = getattr(sender, "_fenced_probe_statuses", {}).pop(
                        id(status), None
                    )
                    if fenced_probe is not None:
                        probe_peer, probe_outcome = fenced_probe
                        probe_outcome[0] = succeeded
                        if succeeded:
                            sender._forget_peer_disconnect_locked(probe_peer)
                    with task.lock:
                        task._native_inflight -= 1
                    retired.set()
                else:
                    active |= status.in_progress
                    pending.append((status, task, peer_rank, retired))
            sender._unreleased_statuses[:] = pending
            if active:
                return False
            with receiver._sessions_lock:
                for rid, entry in list(receiver._sessions.items()):
                    if isinstance(entry, weakref.ReferenceType) and entry() is None:
                        del receiver._sessions[rid]
                # A closed receive can still have a writer holding the old registration.
                if receiver._sessions or receiver._sleep_tracker:
                    return False
                old_agent = self._agent
                try:
                    if old_agent is not None:
                        old_agent.shutdown()
                        self._agent = None
                    check_deadline()
                    # Only terminal handles may reach teardown. Interrupted writes
                    # remain rooted and are polled above until they are terminal.
                    _retire_unreleased_statuses(sender._unreleased_statuses)
                    getattr(sender, "_fenced_probe_statuses", {}).clear()
                    if sender._shutdown_requested:
                        self._registered_mem.clear()
                        return True
                    agent = self._new_agent()
                    try:
                        check_deadline()
                        for desc in self._registered_mem:
                            agent.register_memory(desc)
                            check_deadline()
                        descriptors = sender._remote_agent_descriptors | {
                            name: descriptor
                            for name, (
                                descriptor,
                                _retry_at,
                            ) in sender._deferred_remote_agents.items()
                        }
                        now = time.monotonic()
                        disconnect_failures = getattr(sender, "_peer_disconnect_failures", {})
                        instance_holds = getattr(sender, "_instance_probe_hold_until", {})
                        for name, descriptor in descriptors.items():
                            pending = sender._deferred_remote_agents.get(name)
                            if pending is not None and disconnect_failures.get(name, 0) > 0:
                                effective_retry_at = max(
                                    pending[1],
                                    instance_holds.get(sender._peer_instance_key(name), 0.0),
                                )
                                if now < effective_retry_at:
                                    sender._loaded_remote_agents.discard(name)
                                    continue
                            try:
                                agent.load_remote_agent(name, descriptor)
                            except RuntimeError as error:
                                logger.warning(f"Dropping unavailable NIXL peer {name}: {error}")
                                sender._deferred_remote_agents[name] = (descriptor, 0.0)
                                sender._remote_agent_descriptors.pop(name, None)
                                sender._loaded_remote_agents.discard(name)
                            else:
                                sender._remote_agent_descriptors[name] = descriptor
                                sender._deferred_remote_agents.pop(name, None)
                                sender._loaded_remote_agents.add(name)
                                getattr(sender, "_peer_rebuild_descriptors", {}).pop(name, None)
                                getattr(sender, "_peer_load_failures", {}).pop(name, None)
                        descriptor = bytes(agent.get_local_agent_desc())
                        check_deadline()
                    except Exception:
                        agent.shutdown()
                        raise
                except Exception as error:
                    logger.error(f"NIXL agent recovery failed; new sends remain fenced: {error}")
                    return False
                self._agent = sender._agent = receiver._agent = agent
                self._rank_info.transfer_engine_info = descriptor
                # The next receive must publish the replacement's descriptor
                # before requesting any writes into its registered regions.
                if getattr(receiver, "_sleep_tracker", None) is not None:
                    # Keep incompatible peers as release blockers, never as usable routes.
                    receiver._sender_ep_instance_map = {
                        endpoint: peer
                        for endpoint, peer in receiver._sender_ep_instance_map.items()
                        if not peer.shared_ucx_progress
                    }
                    receiver._reap_at = 0.0
                else:
                    receiver._sender_ep_instance_map.clear()
                receiver._refresh_registrations = set(receiver._sender_ep_instance_map)
                if receiver._kv_binding_version:
                    receiver._kv_binding_version += 1
                sender._agent_generation += 1
                sender._agent_failed = False
                logger.warning(
                    f"Recovered NIXL agent {agent.name}, generation={sender._agent_generation}"
                )
                return True

    def _register_kv_cache(self):
        assert self._rank_info.page_table is not None
        for memory_type in ("VRAM", "DRAM"):
            memory_descs = get_unique_pool_memory_descs(
                self._rank_info.page_table, self._rank_info.device_id, memory_type
            )
            if memory_descs:
                reg_memory_desc = RegMemoryDescs(memory_type, memory_descs)
                self._agent.register_memory(reg_memory_desc)
                logger.debug(f"Registered {memory_type} KV cache memory: {memory_descs}")
                self._registered_mem.append(reg_memory_desc)
                self._kv_registrations.append(reg_memory_desc)

    def _register_aux_buffer(self):
        assert self._aux_buffer is not None
        aux_meta = self._aux_buffer.meta
        non_empty = get_non_empty_aux_indices(
            aux_meta.ptrs, aux_meta.size, "auxiliary registration"
        )
        ptr_descs = []
        for i in non_empty:
            ptr_descs.append((aux_meta.ptrs[i], aux_meta.size[i], 0, f"aux_buffer_ptr_{i}"))
        if not ptr_descs:
            return
        reg_memory_desc = RegMemoryDescs("DRAM", ptr_descs)
        self._agent.register_memory(reg_memory_desc)
        logger.debug(f"Registered auxiliary buffer memory with transfer agent: {reg_memory_desc}")
        self._registered_mem.append(reg_memory_desc)

    @property
    def rank_info_server_endpoint(self) -> Optional[str]:
        return self._rank_info_server.endpoint if self._rank_info_server is not None else None

    @property
    def sender_endpoint(self) -> str:
        return self._sender.endpoint

    @property
    def page_table(self):
        assert self._rank_info is not None
        return self._rank_info.page_table

    def set_scatter_order_stream(self, stream_handle: int) -> bool:
        """Order the transfer-agent bounce receive scatters on ``stream_handle`` (a cudaStream_t).

        Only meaningful with the C++ transfer-agent bounce active; otherwise a no-op that returns
        False. The scatter then runs between the model forwards enqueued on that stream instead of
        concurrently with them.
        """
        agent = self._agent
        if (
            agent is None
            or self._config.agent_buffer_size_mb <= 0
            or not getattr(agent, "bounce_enabled", False)
        ):
            return False
        armed = bool(agent.set_scatter_order_stream(int(stream_handle)))
        logger.info(
            f"TransferWorker: bounce receive scatters "
            f"{'ordered on the execution stream' if armed else 'stay on private copy streams'} "
            f"(agent={agent.name})"
        )
        return armed

    def prepare_shutdown(self) -> None:
        """Stop listeners and transfers, refusing active owners; retain registrations."""
        if getattr(self, "_shutdown_prepared", False):
            return
        self.request_shutdown()
        receiver = getattr(self, "_receiver", None)
        if receiver is not None:
            tracker = getattr(receiver, "_sleep_tracker", None)
            if tracker:
                # Keep the listeners and pools alive until closed receives retire.
                tracker.wait_for_retirement(receiver, time.monotonic() + _SLEEP_DRAIN_TIMEOUT_S)
        recovery_stop = getattr(self, "_agent_recovery_stop", None)
        if recovery_stop is not None:
            recovery_stop.set()
            recovery_thread = self._agent_recovery_thread
            if recovery_thread is not None:
                recovery_thread.join()
        sender = getattr(self, "_sender", None)
        if sender is not None and getattr(sender, "_unreleased_statuses", ()):
            with sender._loaded_remote_agents_lock, sender._agent_operation_gate.metadata():
                if self._agent is not None:
                    self._agent.shutdown()
                    self._agent = None
                _retire_unreleased_statuses(sender._unreleased_statuses)
                self._registered_mem.clear()
        watchdog = getattr(self, "_retirement_watchdog", None)
        if watchdog is not None:
            watchdog.require_retired()
            watchdog.stop()
        # Use getattr guards: __init__ may have failed partway, leaving some
        # attributes unset.  Without them, __del__ -> shutdown() raises
        # AttributeError and ZMQ resources from already-created sub-objects
        # are never cleaned up.
        rank_info_server = getattr(self, "_rank_info_server", None)
        sender = getattr(self, "_sender", None)
        if sender is not None:
            sender.shutdown()
        if receiver is not None:
            receiver.shutdown()
        if rank_info_server is not None:
            rank_info_server.shutdown()
        self._shutdown_prepared = True

    def shutdown(self) -> None:
        """Finish shutdown by releasing registrations and the transfer agent."""
        if getattr(self, "_shutdown", False):
            return
        self.prepare_shutdown()
        self._shutdown = True
        # For prompt unpinning, callers unmap KV pools before deregistration.
        # UCX shared GDRCopy caching otherwise retains the pinned pages until
        # a later registration. prepare_shutdown() retains registrations.
        agent = getattr(self, "_agent", None)
        if agent is not None:
            try:
                if getattr(agent, "bounce_enabled", False):
                    logger.info(
                        f"TransferWorker.shutdown: agent {agent.name} bounce_submit_count="
                        f"{agent.bounce_submit_count} bounce_reject_count={agent.bounce_reject_count}"
                    )
            except Exception as e:  # observability only; never skip deregister/shutdown below
                logger.debug(f"TransferWorker.shutdown: bounce counters unavailable: {e}")
            registered = getattr(self, "_registered_mem", [])
            while registered:
                desc = registered.pop(0)
                try:
                    agent.deregister_memory(desc)
                except Exception as e:
                    logger.warning(f"TransferWorker.shutdown: deregister_memory failed: {e}")
            try:
                agent.shutdown()
            except Exception as e:
                logger.warning(f"TransferWorker.shutdown: agent.shutdown error: {e}")
            self._agent = None

    def __del__(self):
        try:
            self.shutdown()
        except Exception as e:
            logger.error(
                f"TransferWorker cleanup failed. Live endpoints retain registered memory: {e}"
            )

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb):
        self.shutdown()

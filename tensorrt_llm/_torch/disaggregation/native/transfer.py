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

import itertools
import math
import os
import queue
import struct
import threading
import time
import weakref
from collections import OrderedDict, deque
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Callable, Dict, Iterable, Iterator, List, Optional, Union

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
from tensorrt_llm._torch.disaggregation.base import Chunk
from tensorrt_llm._torch.disaggregation.base.agent import (
    BaseTransferAgent,
    MemoryDescs,
    MemoryType,
    RegMemoryDescs,
    TransferOp,
    TransferRequest,
)
from tensorrt_llm._torch.disaggregation.base.transfer import (
    ReceiverBase,
    RxSessionBase,
    SenderBase,
    SessionArgsBase,
    SessionStatus,
    TxSessionBase,
    WaitResult,
)
from tensorrt_llm._torch.disaggregation.native.auxiliary import (
    AuxBuffer,
    build_aux_transfer_layout,
    get_non_empty_aux_indices,
)
from tensorrt_llm._torch.disaggregation.native.messenger import ZMQMessenger, decode_message
from tensorrt_llm._torch.disaggregation.native.mixers.attention.peer import AttentionPolicy
from tensorrt_llm._torch.disaggregation.native.mixers.ssm.peer import (
    MambaPolicy,
    mamba_receiver_payload_bytes,
)
from tensorrt_llm._torch.disaggregation.native.peer import PeerOverlap, PeerRegistrar
from tensorrt_llm._torch.disaggregation.native.perf_logger import PerfTimer, perf_log_manager
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
from tensorrt_llm._torch.disaggregation.native.retirement import (
    QuiescenceFatalEvent,
    RetirementDeadline,
    RetirementWatchdog,
)
from tensorrt_llm._torch.disaggregation.native.utils import get_local_ip
from tensorrt_llm._torch.disaggregation.nixl.agent import NixlTransferAgent
from tensorrt_llm._torch.disaggregation.pp_context_server import pp_uneven_fanin_setting
from tensorrt_llm._torch.disaggregation.resource.kv_extractor import KVRegionExtractorV1
from tensorrt_llm._torch.disaggregation.resource.page import CacheKind, KVCachePageTable, MapperKind
from tensorrt_llm._torch.disaggregation.resource.utils import get_unique_pool_memory_descs
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
from tensorrt_llm._utils import CUASSERT, nvtx_range
from tensorrt_llm.disaggregated_params import DisaggregatedParams, DisaggScheduleStyle

if TYPE_CHECKING:
    from .bounce import Config

AttentionTypeCpp = tensorrt_llm.bindings.internal.batch_manager.AttentionType
LlmRequestType = tensorrt_llm.bindings.internal.batch_manager.LlmRequestType

# Number of worker threads for KV transfer queues (default: 1)
KV_TRANSFER_NUM_THREADS = int(os.environ.get("TRTLLM_KV_TRANSFER_NUM_THREADS", "1"))

# Coalesce a PP fan-in whose stages hold different layer counts (or layer groups with different
# slot sizes) into one bounce region with an exact per-writer layout. Read once; only the
# generation (receiver) side decides, the context side follows the request it gets. True / False
# as TRTLLM_KV_BOUNCE_PP_UNEVEN_FANIN is set, None (unset) for the automatic rule
# (pp_context_server.pp_uneven_fanin_setting).
KV_BOUNCE_PP_UNEVEN_FANIN = pp_uneven_fanin_setting()

# Keep standalone TxSession waits responsive to cancellation even when callers
# do not configure a sender-future wait slice.
_FALLBACK_TX_WAIT_SLICE_S = 1.0
# Keep direct/standalone TxSession block-all waits finite when the caller omits
# an overall deadline. KvCacheTransceiverV2 requires a configured transfer
# timeout before it creates either sender or receiver sessions.
_FALLBACK_TX_OVERALL_TIMEOUT_S = 60.0


def _dflash_state():
    """The DFlash drafter-state registry when TRTLLM_DFLASH_DISAGG_STATE=1, else None (lazy import)."""
    if os.environ.get("TRTLLM_DFLASH_DISAGG_STATE", "0") != "1":
        return None
    from tensorrt_llm._torch.speculative.dflash import disagg_state_registry

    return disagg_state_registry()


class _TransferNotSubmittedError(RuntimeError):
    """The sender rejected an operation before the backend could access memory."""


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
    bounce_dst_base: Optional[int] = None
    # Size of this writer's bounce sub-region under an exact fan-in layout; None otherwise.
    bounce_dst_capacity: Optional[int] = None
    # Just-in-time grant (TRTLLM_KV_BOUNCE_JIT on the receiver): each writer asks the receiver for
    # its bounce slot (BOUNCE_GRANT_REQUEST) right before it gathers, instead of carrying a base here.
    bounce_jit: bool = False
    # KV round trip (TRTLLM_KV_ROUND_TRIP=1 on the receiver): the return path the receiver can give the chain back on.
    round_trip_return: Optional[str] = None
    # [dst_ptr, nbytes] of the receiver's DFlash drafter-state staging slot
    # (TRTLLM_DFLASH_DISAGG_STATE=1); absent otherwise.
    dflash_state: Optional[list] = None

    def to_bytes(self) -> bytes:
        fields = {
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
            "bounce_dst_base": self.bounce_dst_base,
        }
        # Only an exact fan-in layout carries a capacity, so the message is unchanged otherwise.
        if self.bounce_dst_capacity is not None:
            fields["bounce_dst_capacity"] = self.bounce_dst_capacity
        # Only a just-in-time request carries the flag, so the message is unchanged otherwise.
        if self.bounce_jit:
            fields["bounce_jit"] = True
        # Only a KV round trip receiver carries a return path, so the message is unchanged otherwise.
        if self.round_trip_return is not None:
            fields["round_trip_return"] = self.round_trip_return
        if self.dflash_state is not None:
            fields["dflash_state"] = [int(x) for x in self.dflash_state]
        return msgpack.packb(fields)

    @classmethod
    def from_bytes(cls, data: bytes) -> "RecvReqInfo":
        d = msgpack.unpackb(data, raw=False)
        d["block_ids_per_layer_groups"] = [
            np.frombuffer(b, dtype=np.int64).copy() for b in d["block_ids_per_layer_groups"]
        ]
        return cls(**d)


@dataclass
class ReadMeta:
    unique_rid: int
    slice_id: int
    target_ranks: Optional[List[int]] = None


class WriteMetaType(Enum):
    KV = "KV"
    AUX = "AUX"


@dataclass
class WriteMeta:
    task: Union[SendTaskBase, "KVRecvTask"]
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
    bounce_dst_base: Optional[int] = None
    # Bytes of non-KV fragments appended to a KV write (the DFlash drafter state);
    # excluded from the attested KV write size the receiver verifies.
    extra_bytes: int = 0
    # Size of this writer's granted bounce slot (just-in-time grant); None otherwise.
    bounce_dst_capacity: Optional[int] = None
    # The receiver grants this writer's bounce slot on request (see RecvReqInfo.bounce_jit).
    bounce_jit: bool = False


class MessageType:
    TERMINATION = b"TERMINATION"
    KV_AGENT_RESULT = b"KV_AGENT_RESULT"
    REQUEST_DATA = b"REQUEST_DATA"
    REQUEST_INSTANCE_INFO = b"REQUEST_INSTANCE_INFO"
    REGISTER_RANK_INFO = b"REGISTER_RANK_INFO"
    AUX_AGENT_RESULT = b"AUX_AGENT_RESULT"
    CANCEL_SESSION = b"CANCEL_SESSION"
    SESSION_QUIESCED = b"SESSION_QUIESCED"
    # Just-in-time bounce grant (TRTLLM_KV_BOUNCE_JIT): a context writer's request on its
    # per-thread DEALER to the receiver ROUTER, and the receiver's in-line reply.
    BOUNCE_GRANT_REQUEST = b"BOUNCE_GRANT_REQUEST"
    BOUNCE_GRANT = b"BOUNCE_GRANT"
    # Cross-instance prefix pull (TLLM_KV_PREFIX_PULL, pyexecutor/kv_cache/prefix_pull.py): a
    # reader's request to an owner's Sender ROUTER, and the owner's reply to the reader's Receiver
    # ROUTER. Without an installed handler both stay unknown message types.
    PREFIX_PULL = b"PREFIX_PULL"
    PREFIX_DATA = b"PREFIX_DATA"
    # Direct store (TRTLLM_KV_BOUNCE_DIRECT_STORE): a context writer asks the receiver ROUTER for
    # the fabric handles of its cache pools on its per-thread DEALER, and the receiver replies.
    DIRECT_STORE_POOLS_REQUEST = b"DIRECT_STORE_POOLS_REQUEST"
    DIRECT_STORE_POOLS = b"DIRECT_STORE_POOLS"
    # Direct store: a context sender's answer to a CANCEL_SESSION that names the receiver rank. It
    # is sent once no fragment store of that request into that receiver can still run or start.
    DIRECT_STORE_FENCED = b"DIRECT_STORE_FENCED"
    # KV round trip (TRTLLM_KV_ROUND_TRIP=1): messages of the KV hand-off move, consumed by native/kv_round_trip. Types
    # that start with KV_ROUND_TRIP_ and are not listed here belong to the configured return transport.
    KV_ROUND_TRIP_RETURN_READY = b"KV_ROUND_TRIP_RETURN_READY"
    KV_ROUND_TRIP_RETURN_ANSWER = b"KV_ROUND_TRIP_RETURN_ANSWER"
    KV_ROUND_TRIP_RETURN_ABORT = b"KV_ROUND_TRIP_RETURN_ABORT"
    KV_ROUND_TRIP_RETURN_FENCED = b"KV_ROUND_TRIP_RETURN_FENCED"
    KV_ROUND_TRIP_RETURN_DROP = b"KV_ROUND_TRIP_RETURN_DROP"
    KV_ROUND_TRIP_PREFIX = b"KV_ROUND_TRIP_"


class PeerIncompatibleError(ValueError):
    """A context peer failed the KV/recurrent-state layout compatibility check.

    Subclasses ValueError so existing ``except ValueError`` handlers still
    match, while letting dispatch_task catch peer incompatibility narrowly and
    fail only the requests targeting that peer instead of crashing the
    executor loop.
    """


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
        self._end_locked(_LogicalOutcome(SessionStatus.ERROR, reason="KV transfer timed out"))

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

    def cancel(self, by_peer: bool) -> None:
        self._end(_LogicalOutcome(SessionStatus.CANCELLED, by_peer=by_peer))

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

    def bind_logical_outcomes(self, outcomes: _LogicalOutcomes) -> None:
        """Join the session before this task is exposed to a worker or caller."""
        self._logical_outcomes = outcomes
        self._logical_index = outcomes.add_task()
        self._retirement = outcomes._retirement

    @property
    def logical_outcome(self) -> Optional[_LogicalOutcome]:
        return self._logical_outcomes.get(self._logical_index)


class _ReceiveOperationOwner:
    """Track destination access independently from a task's logical result."""

    def __init__(self, retirement: Optional[RetirementDeadline] = None) -> None:
        self._retirement = retirement
        self._lock = threading.Lock() if retirement is None else retirement.lock
        self._publication_pending = False
        self._cancelled_unpublished = False
        self._expected_writers: Optional[int] = None
        self._writer_cohort: Optional[frozenset[int]] = None
        self._writer_candidates: Optional[frozenset[int]] = None
        self._published_writers: Optional[frozenset[int]] = None
        self._quiesced_sessions: set[int] = set()
        self._writer_results: dict[int, bool] = {}
        self._in_doubt_writers: set[int] = set()
        self._settled_writers: set[int] = set()
        self._publication_failed = False
        self._local_completion_pending = False
        self._invalid_evidence = False

    def _settle_if_drained_locked(self) -> None:
        """Remove this claim only after the complete cohort and local work settle."""
        if self._retirement is not None and self._resources_drained_locked():
            self._retirement.settle(self)

    def _invalidate_evidence_locked(self) -> None:
        """Quarantine conflicting proof, including proof disputed after settlement."""
        self._invalid_evidence = True
        if self._retirement is not None:
            self._retirement.retain_unproven(self, "invalid receive ownership evidence")

    def begin_publication(self) -> None:
        with self._lock:
            if self._publication_pending or self._expected_writers is not None:
                raise RuntimeError("destination publication was already started")
            self._publication_pending = True

    def seal_writer_cohort(
        self,
        expected_writers: int,
        writer_cohort: Optional[set[int]] = None,
        *,
        published_writers: Optional[set[int]] = None,
    ) -> None:
        if expected_writers < 0:
            raise ValueError(f"expected_writers must be non-negative, got {expected_writers}")
        cohort = None if writer_cohort is None else frozenset(writer_cohort)
        candidates = cohort if published_writers is None else frozenset(published_writers)
        if cohort is not None and len(cohort) != expected_writers:
            raise ValueError(
                f"writer cohort has {len(cohort)} member(s), expected {expected_writers}"
            )
        if candidates is not None and (
            len(candidates) < expected_writers or (cohort is not None and not cohort <= candidates)
        ):
            raise ValueError("published candidates must cover every eligible writer")
        with self._lock:
            if self._expected_writers is not None:
                if (
                    self._expected_writers != expected_writers
                    or self._writer_cohort != cohort
                    or self._writer_candidates != candidates
                ):
                    raise RuntimeError("writer cohort was already sealed differently")
                return
            self._expected_writers = expected_writers
            self._writer_cohort = cohort
            self._writer_candidates = candidates
            self._published_writers = candidates

    def finish_publication(self) -> None:
        """Record that every authorized REQUEST_DATA message was sent."""
        with self._lock:
            self._publication_pending = False
            self._settle_if_drained_locked()

    def abort_publication(self, published_writers: set[int]) -> None:
        """Close a failed fan-out around the writers whose sends succeeded."""
        with self._lock:
            published = frozenset(published_writers)
            if self._writer_cohort is not None and not published.issubset(self._writer_cohort):
                self._invalidate_evidence_locked()
                raise RuntimeError("publication recorded a writer outside the sealed cohort")
            if not (self._writer_results.keys() | self._in_doubt_writers) <= published:
                self._invalidate_evidence_locked()
                raise RuntimeError("terminal evidence came from an unpublished writer")
            self._expected_writers = len(published)
            self._writer_cohort = frozenset(published)
            self._published_writers = published
            self._publication_failed = True
            self._cancelled_unpublished = not published
            self._publication_pending = False
            self._settle_if_drained_locked()

    def cancel_unpublished(self) -> bool:
        """Close a publication that did not authorize a remote writer."""
        with self._lock:
            if self._invalid_evidence:
                return False
            if self._expected_writers is not None:
                return self._cancelled_unpublished
            self._cancelled_unpublished = True
            self._expected_writers = 0
            self._writer_cohort = frozenset()
            self._published_writers = frozenset()
            self._publication_pending = False
            self._settle_if_drained_locked()
            return True

    def record_session_quiesced(self, peer_rank: int) -> None:
        """Record no-future-access proof without inventing a per-piece result."""
        with self._lock:
            if self._writer_candidates is None or peer_rank not in self._writer_candidates:
                self._invalidate_evidence_locked()
                raise RuntimeError(f"session acknowledgment from unknown writer {peer_rank}")
            if self._published_writers is not None and peer_rank in self._published_writers:
                self._quiesced_sessions.add(peer_rank)
                self._settle_if_drained_locked()

    def record_writer_in_doubt(self, peer_rank: int) -> bool:
        """Retain ownership after a writer reports no safe terminal evidence."""
        with self._lock:
            if self._expected_writers is None:
                self._invalidate_evidence_locked()
                raise RuntimeError(
                    f"writer {peer_rank} reported ambiguous evidence before publication"
                )
            if self._writer_cohort is not None and peer_rank not in self._writer_cohort:
                self._invalidate_evidence_locked()
                raise RuntimeError(f"writer {peer_rank} is outside the sealed cohort")
            if peer_rank in self._in_doubt_writers or peer_rank in self._settled_writers:
                return False
            self._in_doubt_writers.add(peer_rank)
            if self._retirement is not None:
                self._retirement.retain_unproven(self, "receive ownership is in doubt")
            return True

    def record_writer_settlement(self, peer_rank: int) -> bool:
        """Accept physical DONE for a writer that previously reported IN_DOUBT.

        Ordinary FAILED is not this proof: it may describe a later, unsubmitted
        chunk while the earlier ambiguous write is still touching the destination.
        """
        with self._lock:
            if self._expected_writers is None or (
                self._writer_cohort is not None and peer_rank not in self._writer_cohort
            ):
                self._invalidate_evidence_locked()
                raise RuntimeError(f"writer {peer_rank} settled outside the published cohort")
            if peer_rank in self._settled_writers:
                return False
            if peer_rank not in self._in_doubt_writers:
                self._invalidate_evidence_locked()
                raise RuntimeError(f"writer {peer_rank} settled without prior ambiguous evidence")
            if self._writer_results.get(peer_rank) is True:
                self._invalidate_evidence_locked()
                raise RuntimeError(f"writer {peer_rank} settled after contradictory success")
            self._writer_results[peer_rank] = False
            self._in_doubt_writers.remove(peer_rank)
            self._settled_writers.add(peer_rank)
            self._settle_if_drained_locked()
            return True

    def record_writer_result(
        self,
        peer_rank: int,
        succeeded: bool,
        *,
        wait_for_local_completion: bool,
    ) -> tuple[bool, bool]:
        """Record one writer and return ``(accepted, all_succeeded)``."""
        with self._lock:
            if self._expected_writers is None:
                self._invalidate_evidence_locked()
                raise RuntimeError(
                    f"writer {peer_rank} reported terminal evidence before publication"
                )
            if self._writer_cohort is not None and peer_rank not in self._writer_cohort:
                self._invalidate_evidence_locked()
                raise RuntimeError(f"writer {peer_rank} is outside the sealed cohort")
            if peer_rank in self._in_doubt_writers:
                if succeeded:
                    self._invalidate_evidence_locked()
                    raise RuntimeError(f"writer {peer_rank} reported success while in doubt")
                return False, False
            previous = self._writer_results.get(peer_rank)
            if previous is not None:
                if previous != succeeded:
                    self._invalidate_evidence_locked()
                    raise RuntimeError(
                        f"writer {peer_rank} reported contradictory terminal evidence"
                    )
                return False, False
            if len(self._writer_results) >= self._expected_writers:
                return False, False
            self._writer_results[peer_rank] = succeeded
            all_reported = len(self._writer_results) == self._expected_writers
            all_succeeded = (
                all_reported and not self._publication_failed and all(self._writer_results.values())
            )
            if all_succeeded and wait_for_local_completion:
                self._local_completion_pending = True
            self._settle_if_drained_locked()
            return True, all_succeeded

    def finish_local_completion(self) -> None:
        with self._lock:
            self._local_completion_pending = False
            self._settle_if_drained_locked()

    @property
    def all_writers_reported(self) -> bool:
        """Whether every writer of the sealed cohort has reported a terminal result."""
        with self._lock:
            return (
                self._expected_writers is not None
                and len(self._writer_results) == self._expected_writers
                and not self._in_doubt_writers
            )

    @property
    def resources_drained(self) -> bool:
        with self._lock:
            return self._resources_drained_locked() and (
                self._retirement is None or self._retirement.can_retire()
            )

    def _resources_drained_locked(self) -> bool:
        """Check physical evidence without consulting the session's other owners."""
        return (
            self._expected_writers is not None
            and (
                len(self._writer_results) == self._expected_writers
                or (
                    self._published_writers is not None
                    and self._published_writers <= self._quiesced_sessions
                )
            )
            and not self._publication_pending
            and not self._local_completion_pending
            and not self._in_doubt_writers
            and not self._invalid_evidence
        )


class AgentResult(Enum):
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    IN_DOUBT = "IN_DOUBT"
    FAILED_QUIESCED = "FAILED_QUIESCED"


# KV_AGENT_RESULT prefix in one struct frame (was ascii frames serialized/parsed under the
# GIL per slice per writer): instance_rank, unique_rid, slice_id, is_last, status,
# transfer_size. The optional bounce tail follows at message[2:].
_KV_RESULT_PREFIX = struct.Struct("<qqq?Bq")
_AGENT_RESULT_CODE = {
    AgentResult.SUCCESS: 0,
    AgentResult.FAILED: 1,
    AgentResult.IN_DOUBT: 2,
    AgentResult.FAILED_QUIESCED: 3,
}
_AGENT_RESULT_BY_CODE = {
    0: AgentResult.SUCCESS,
    1: AgentResult.FAILED,
    2: AgentResult.IN_DOUBT,
    3: AgentResult.FAILED_QUIESCED,
}


# BOUNCE_GRANT_REQUEST: instance_rank, unique_rid, receiver_slice_id, nbytes, nonce. The signed
# fields match _KV_RESULT_PREFIX.
_GRANT_REQ = struct.Struct("<qqqqQ")
# BOUNCE_GRANT: nonce, verdict (bounce.core.JitVerdict: NO=0, GRANT=1, RETRY=2), base, capacity.
_GRANT_REPLY = struct.Struct("<QBqq")
# One grant round trip; a reply that does not arrive in time sends that flow per-fragment.
_JIT_REPLY_TIMEOUT_S = 0.1
# Pause between grant requests while the receive region is full.
_JIT_RETRY_SLEEP_S = 0.002
# DIRECT_STORE_POOLS_REQUEST: nonce. DIRECT_STORE_POOLS: nonce, then the export payload (empty when
# the receiver does not export).
_DIRECT_STORE_NONCE = struct.Struct("<Q")
# The receiver builds its export once (one handle probe over every pool); allow for that.
_DIRECT_STORE_REPLY_TIMEOUT_S = 60.0
# Direct store: how long a failed or cancelled receive keeps its destination pages while a context
# sender has neither reported every fragment store nor answered the cancellation with
# DIRECT_STORE_FENCED. Past it the sender is taken as gone and the pages are released.
_DIRECT_STORE_FENCE_TIMEOUT_S = 120.0


@dataclass
class _ParkedFlow:
    """A KV flow whose grant ask was answered RETRY, parked on its worker thread until it is granted
    or its wait budget runs out. Everything later of the same (request, peer) waits behind it."""

    write_meta: "WriteMeta"
    session: object
    task: object
    timer: object
    parked_at: float
    deadline: float
    next_try: float
    asks: int = 1


def _flow_key(item) -> Optional[tuple]:
    """The (unique_rid, peer_rank) stream a worker queue item belongs to, or None if it carries no
    key. Items of one stream are routed to one worker and must stay in order there."""
    if isinstance(item, tuple):
        return item[2] if len(item) > 2 else None
    unique_rid = getattr(item, "unique_rid", None)
    peer_rank = getattr(item, "peer_rank", None)
    if unique_rid is None or peer_rank is None:
        return None
    return (unique_rid, peer_rank)


def _make_kv_result_msg(
    instance_rank, unique_rid, slice_id, is_last_slice, agent_result, transfer_size=0, tail=None
):
    """Build a KV_AGENT_RESULT message. ALL result sends (success AND failed/cancelled) must go
    through this single binary frame so the receiver's _KV_RESULT_PREFIX.unpack never hits a stale
    ascii payload (which would fail to decode and leave the RX task stuck forever)."""
    msg = [
        MessageType.KV_AGENT_RESULT,
        _KV_RESULT_PREFIX.pack(
            int(instance_rank),
            int(unique_rid),
            int(slice_id),
            bool(is_last_slice),
            _AGENT_RESULT_CODE[agent_result],
            int(transfer_size),
        ),
    ]
    if tail:
        msg += tail
    return msg


def _make_aux_result_msg(instance_rank: int, unique_rid: int, result: AgentResult) -> list[bytes]:
    return [
        MessageType.AUX_AGENT_RESULT,
        str(instance_rank).encode("ascii"),
        str(unique_rid).encode("ascii"),
        result.value.encode("ascii"),
    ]


class _PhysicalOperationState(Enum):
    """Sender-side evidence for one peer's access to a task's source memory.

    The legal forward paths are::

        ADMITTED -> NOT_SUBMITTED
        ADMITTED -> SUBMITTING -> SUBMITTED -> BACKEND_DONE
        SUBMITTING -> IN_DOUBT
        SUBMITTED -> IN_DOUBT -> BACKEND_DONE (same retained status reports DONE)

    Only NOT_SUBMITTED and BACKEND_DONE prove that the operation can no longer
    access the source. An IN_DOUBT operation without a retained backend status
    cannot retire. Repeating a terminal transition is idempotent, and repeating
    IN_DOUBT preserves the retained backend evidence.
    """

    ADMITTED = "ADMITTED"
    SUBMITTING = "SUBMITTING"
    SUBMITTED = "SUBMITTED"
    NOT_SUBMITTED = "NOT_SUBMITTED"
    BACKEND_DONE = "BACKEND_DONE"
    IN_DOUBT = "IN_DOUBT"


_DRAINED_PHYSICAL_OPERATION_STATES = frozenset(
    (_PhysicalOperationState.NOT_SUBMITTED, _PhysicalOperationState.BACKEND_DONE)
)


@dataclass
class _PhysicalOperation:
    """State plus strong backend roots retained until physical quiescence."""

    state: _PhysicalOperationState
    request: Optional[TransferRequest] = None
    status: Optional[object] = None


@dataclass
class _PendingSettlement:
    write_meta: WriteMeta
    initial_report: Optional[list[bytes]]
    send_slot_id: Optional[int] = None
    backend_done: bool = False
    report_error_logged: bool = False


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
        self._physical_lock = threading.Lock()
        self._physical_operations: dict[int, _PhysicalOperation] = {}

    def bind_logical_outcomes(self, outcomes: _LogicalOutcomes) -> None:
        """Bind session outcome and deadline before exposing the task to workers.

        Args:
            outcomes: The session's stable logical-result arbiter.
        """
        super().bind_logical_outcomes(outcomes)
        if self._retirement is not None:
            self._physical_lock = self._retirement.lock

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
        with self._physical_lock:
            if peer_rank in self._physical_operations:
                return False
            self._physical_operations[peer_rank] = _PhysicalOperation(
                _PhysicalOperationState.ADMITTED
            )
            return True

    def _require_physical_operation_locked(
        self,
        peer_rank: int,
        expected_states: tuple[_PhysicalOperationState, ...],
    ) -> _PhysicalOperation:
        operation = self._physical_operations.get(peer_rank)
        if operation is None:
            raise RuntimeError(f"physical operation {peer_rank} was not admitted")
        if operation.state not in expected_states:
            expected = ", ".join(state.value for state in expected_states)
            raise RuntimeError(
                f"physical operation {peer_rank} is {operation.state.value}, expected {expected}"
            )
        return operation

    def begin_backend_submission(
        self,
        peer_rank: int,
        request: TransferRequest,
    ) -> None:
        with self._physical_lock:
            operation = self._require_physical_operation_locked(
                peer_rank, (_PhysicalOperationState.ADMITTED,)
            )
            if self._retirement is not None and not self._retirement.expose(operation):
                operation.state = _PhysicalOperationState.NOT_SUBMITTED
                raise _TransferNotSubmittedError("source retirement admission is closed")
            operation.request = request
            operation.state = _PhysicalOperationState.SUBMITTING

    def record_backend_submission(self, peer_rank: int, status: object) -> None:
        with self._physical_lock:
            operation = self._require_physical_operation_locked(
                peer_rank, (_PhysicalOperationState.SUBMITTING,)
            )
            operation.status = status
            operation.state = _PhysicalOperationState.SUBMITTED

    def mark_physical_operation_in_doubt(self, peer_rank: int) -> None:
        with self._physical_lock:
            operation = self._require_physical_operation_locked(
                peer_rank,
                (
                    _PhysicalOperationState.SUBMITTING,
                    _PhysicalOperationState.SUBMITTED,
                    _PhysicalOperationState.IN_DOUBT,
                ),
            )
            operation.state = _PhysicalOperationState.IN_DOUBT
            if self._retirement is not None:
                self._retirement.request_drain("backend quiescence unproven")

    def retire_unsubmitted_physical_operation(self, peer_rank: int) -> None:
        with self._physical_lock:
            operation = self._require_physical_operation_locked(
                peer_rank,
                (
                    _PhysicalOperationState.ADMITTED,
                    _PhysicalOperationState.NOT_SUBMITTED,
                ),
            )
            operation.state = _PhysicalOperationState.NOT_SUBMITTED

    def retire_backend_done_physical_operation(self, peer_rank: int) -> bool:
        with self._physical_lock:
            operation = self._require_physical_operation_locked(
                peer_rank,
                (
                    _PhysicalOperationState.SUBMITTED,
                    _PhysicalOperationState.BACKEND_DONE,
                ),
            )
            if operation.state is _PhysicalOperationState.BACKEND_DONE:
                return True
            if self._retirement is not None and not self._retirement.settle(operation):
                operation.state = _PhysicalOperationState.IN_DOUBT
                return False
            operation.request = None
            operation.status = None
            operation.state = _PhysicalOperationState.BACKEND_DONE
            return True

    def poll_in_doubt_physical_operation(self, peer_rank: int) -> bool:
        """Retire once, only after a fresh DONE query on the retained status.

        Polling does not change the task's logical outcome. Keep strong local
        roots across the query, and reject a result if its operation changed.
        """
        with self._physical_lock:
            operation = self._physical_operations.get(peer_rank)
            if operation is None or operation.state is not _PhysicalOperationState.IN_DOUBT:
                return False
            request, status = operation.request, operation.status
        if status is None:
            return False
        try:
            completed = status.is_completed()
        except Exception:
            # A backend query failure is not evidence that its accessors stopped.
            return False
        if completed is not True:
            return False
        with self._physical_lock:
            if (
                self._physical_operations.get(peer_rank) is not operation
                or operation.state is not _PhysicalOperationState.IN_DOUBT
                or operation.request is not request
                or operation.status is not status
            ):
                return False
            if self._retirement is not None and not self._retirement.settle(operation):
                return False
            operation.request = None
            operation.status = None
            operation.state = _PhysicalOperationState.BACKEND_DONE
            return True

    def has_started_physical_operation(self, peer_rank: int) -> bool:
        with self._physical_lock:
            return peer_rank in self._physical_operations

    @property
    def resources_drained(self) -> bool:
        with self._physical_lock:
            return (self._retirement is None or self._retirement.can_retire()) and all(
                operation.state in _DRAINED_PHYSICAL_OPERATION_STATES
                for operation in self._physical_operations.values()
            )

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


@dataclass(frozen=True)
class _DirectStoreFence:
    """A FIFO marker behind every queued fragment store of one request into one receiver rank.

    It rides the worker queue that ``Sender._enqueue`` picks for that (request, receiver rank), so a
    worker reaches it only after every store queued before it has finished: a direct store waits for
    its copy before returning. The session was cancelled before the marker was queued, so a store
    queued after it finds the session cancelled and moves nothing.
    """

    unique_rid: int
    peer_rank: int
    endpoint: str


class Sender(SenderBase):
    # KV round trip (TRTLLM_KV_ROUND_TRIP=1): listener-thread handler of KV_ROUND_TRIP_* messages, set by
    # native/kv_round_trip/runtime.py.
    _round_trip_listener: Optional[Callable[[bytes, bytes, bytes], None]] = None
    #: The unified KV pool's hand-off table (kv_pool/ctx_side.handoff_table), while TRTLLM_KV_POOL is on; else None
    #: and the pool package is never imported. Class-level so a sender assembled without ``__init__`` has none.
    _kv_pool_peers = None
    # Time-to-live for orphaned RecvReqInfo entries (seconds).
    # In gen-first ADP broadcast, non-assigned DP ranks accumulate
    # RecvReqInfo that never gets consumed.  Entries older than this
    # are evicted during periodic sweeps.
    _STALE_REQ_INFO_TTL_S = 120.0

    # Set by TransferWorker.set_prefix_pull_handlers; called on the listener thread.
    _prefix_pull_handler: Optional[Callable[[bytes], None]] = None

    def __init__(
        self,
        peer_registrar: PeerRegistrar,
        agent: BaseTransferAgent,
        bounce=None,
        enforce_physical_ownership: bool = False,
        retirement_watchdog: Optional[RetirementWatchdog] = None,
    ) -> None:
        self._registrar = peer_registrar
        self._device_id = peer_registrar.self_rank_info.device_id
        self._agent = agent
        self._bounce = bounce
        self._enforce_physical_ownership = enforce_physical_ownership
        self._retirement_watchdog = retirement_watchdog
        self._peer_requests: dict = {}
        self._peer_requests_timestamps: dict[int, float] = {}  # unique_rid -> insert time
        self._peer_requests_lock = threading.Lock()
        if os.environ.get("TRTLLM_KV_POOL", "off").strip() not in ("", "off"):
            from tensorrt_llm._torch.pyexecutor.kv_pool.ctx_side import handoff_table

            self._kv_pool_peers = handoff_table()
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
        self._pending_session_quiescence: dict[tuple[int, int], _SessionQuiescence] = {}
        self._shutdown = False
        self._shutdown_requested = False
        self._instance_rank = self._registrar.self_rank_info.instance_rank
        # Just-in-time bounce grant: how long one flow keeps asking while the receiver's region is
        # full (TRTLLM_KV_BOUNCE_JIT_WAIT_MS), and the nonce that pairs each request with its reply.
        self._bounce_jit_wait_s = 0.0
        self._jit_park = False
        if getattr(bounce, "enabled", False):
            from .bounce.config import bounce_jit_park_from_env, bounce_jit_wait_ms_from_env

            self._bounce_jit_wait_s = bounce_jit_wait_ms_from_env() / 1000.0
            self._jit_park = bounce_jit_park_from_env()
        self._jit_nonce = itertools.count(1)
        # Opt-in direct store (TRTLLM_KV_BOUNCE_DIRECT_STORE): copy KV fragments straight into the
        # receiver's cache pool over the fabric instead of through bounce regions.
        self._direct_store = None
        from .bounce.direct_store import direct_store_ctas_from_env, direct_store_from_env

        if direct_store_from_env():
            from .bounce.direct_store import DirectStoreWriter

            self._direct_store = DirectStoreWriter(self._device_id, direct_store_ctas_from_env())
            logger.info(
                "[kv-bounce] direct store on (writer): KV fragments are stored straight into the "
                f"receiver's cache pool with {direct_store_ctas_from_env()} programs"
            )
        # Guards concurrent add() from the listener thread.
        self._loaded_remote_agents: set[str] = set()
        self._loaded_remote_agents_lock = threading.Lock()
        self._ownership_poisoned: Optional[Exception] = None
        self._ownership_poison_lock = (
            threading.Lock() if retirement_watchdog is None else retirement_watchdog.lock
        )
        self._num_threads = KV_TRANSFER_NUM_THREADS
        self._send_task_queues: List[queue.Queue] = [
            queue.Queue() for _ in range(self._num_threads)
        ]
        # Each dictionary belongs to its worker, preserving that peer stream's
        # result ordering and ZMQ socket affinity even after the first failure.
        self._pending_settlements: list[dict[tuple[SendTaskBase, int], _PendingSettlement]] = [
            {} for _ in range(self._num_threads)
        ]
        # Per worker (owned by its thread): flows parked on a grant RETRY, in park order, keyed by
        # their (unique_rid, peer_rank) stream, and the later items of a parked stream, in order.
        self._parked: List["OrderedDict[tuple, _ParkedFlow]"] = [
            OrderedDict() for _ in range(self._num_threads)
        ]
        self._held: List[Dict[tuple, deque]] = [{} for _ in range(self._num_threads)]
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

    def _add_req_info(self, unique_rid: int, instance_rank: int, req_info: RecvReqInfo):
        with self._peer_requests_lock:
            if unique_rid not in self._peer_requests:
                self._peer_requests[unique_rid] = {}
                self._peer_requests_timestamps[unique_rid] = time.monotonic()
            self._peer_requests[unique_rid][instance_rank] = req_info
        peers = getattr(self, "_kv_pool_peers", None)
        if peers is not None:
            # The unified KV pool registers the generation rank as the owner at release_transfer, after
            # TxSession.close -> clear_session has deleted this entry: the peer's identity is copied now.
            peers.note(unique_rid, req_info.instance_name, instance_rank, req_info.unique_rid)

    def round_trip_peer_snapshot(self, unique_rid: int) -> list[tuple[RecvReqInfo, Optional[str]]]:
        """KV round trip: every receiver's request info of ``unique_rid`` with the receiver's reply endpoint.

        Taken while the send session is still registered (before it is retired).
        """
        with self._peer_requests_lock:
            req_info_map = self._peer_requests.get(unique_rid)
            req_infos = list(req_info_map.values()) if req_info_map else []
        out = []
        for req_info in req_infos:
            try:
                peer_ri = self._registrar.get_peer_rank_info(
                    req_info.instance_name, req_info.instance_rank
                )
                endpoint = peer_ri.self_endpoint
            except (KeyError, ValueError, AttributeError):
                endpoint = None
            out.append((req_info, endpoint))
        return out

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

    def sweep_stale_req_infos(self):
        """Evict RecvReqInfo entries that have no matching TxSession and exceed the TTL.

        Called opportunistically from the listener thread when a new REQUEST_DATA
        arrives. With gen-first ADP broadcast, non-assigned DP ranks accumulate
        entries that are never consumed; this sweep prevents unbounded growth.
        """
        now = time.monotonic()
        with self._peer_requests_lock:
            stale_rids = [
                rid
                for rid, ts in self._peer_requests_timestamps.items()
                if now - ts > self._STALE_REQ_INFO_TTL_S
            ]
        if not stale_rids:
            return
        for rid in stale_rids:
            with self._sessions_lock, self._peer_requests_lock:
                if rid not in self._sessions and rid in self._peer_requests:
                    self._peer_requests.pop(rid, None)
                    self._peer_requests_timestamps.pop(rid, None)
                    logger.debug(f"Swept stale RecvReqInfo for rid={rid}")

    def setup_session(self, tx_session: "TxSession"):
        unique_rid = tx_session.disagg_request_id
        pre_cancel = False
        cancelled_by_peer = False
        with self._sessions_lock:
            if self._shutdown_requested:
                raise RuntimeError("cannot create a TxSession after Sender shutdown")
            if self._enforce_physical_ownership and unique_rid in self._sessions:
                raise RuntimeError("cannot replace an owned TxSession")
            if unique_rid in self._pre_cancelled_rids:
                pre_cancel = True
                cancelled_by_peer = self._pre_cancelled_rids[unique_rid]
                if not self._enforce_physical_ownership:
                    self._pre_cancelled_rids.pop(unique_rid)
            if not (pre_cancel and self._enforce_physical_ownership):
                self._sessions[unique_rid] = (
                    tx_session if self._enforce_physical_ownership else weakref.ref(tx_session)
                )
        if pre_cancel:
            if self._enforce_physical_ownership:
                tx_session.cancel_local(by_peer=cancelled_by_peer, report_unsubmitted_aux=False)
                # Make the cancelled session visible only after its terminal
                # state and the previously saved requests are captured. Late
                # creation cannot reopen admission while the listener
                # acknowledges the generation-first cancellation.
                with self._sessions_lock:
                    if self._shutdown_requested:
                        raise RuntimeError("cannot create a TxSession after Sender shutdown")
                    if unique_rid in self._sessions:
                        raise RuntimeError("cannot replace an owned TxSession")
                    # Keep the fence for this immutable request ID after
                    # session cleanup, so delayed creation cannot reopen it.
                    with self._peer_requests_lock:
                        req_infos = list(self._peer_requests.get(unique_rid, {}).values())
                    self._sessions[unique_rid] = tx_session
                for info in req_infos:
                    self._queue_session_quiescence(
                        unique_rid, info.instance_name, info.instance_rank
                    )
            else:
                tx_session.cancel(by_peer=cancelled_by_peer)
            return

        req_info = self._get_first_req_info(unique_rid)

        if req_info:
            peer_ri = self._registrar.get_peer_rank_info(
                req_info.instance_name, req_info.instance_rank
            )
            expected_count = len(self._registrar.get_peer_overlap(peer_ri, peer_ri.dp_rank).ranks)
            if self._is_req_ready(unique_rid, expected_count):
                with tx_session.lock:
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

    def _enqueue(self, write_meta: WriteMeta):
        # Route by (unique_rid, peer_rank) so that:
        # - Same peer's slices stay ordered on one thread (is_last_slice correctness)
        # - Different peers can run on different threads (better load balancing)
        thread_idx = hash((write_meta.unique_rid, write_meta.peer_rank)) % self._num_threads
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
        if endpoint not in dealers:
            dealers[endpoint] = ZMQMessenger(mode="DEALER", endpoint=endpoint)
        return dealers[endpoint]

    def _note_jit(self, event: str, value: float = 0.0) -> None:
        """Count a sender-side grant event in the bounce transport's periodic [kv-bounce] line."""
        note = getattr(getattr(self, "_bounce", None), "note_jit_send", None)
        if note is not None:
            try:
                note(event, value)
            except Exception as e:  # counters must never fail a transfer
                logger.warning_once(
                    f"[kv-bounce] jit: counter update failed: {e}", key="kv-jit-note"
                )

    def _ask_bounce_grant_once(self, write_meta: WriteMeta) -> str:
        """Ask the receiver once for this writer's bounce slot (TRTLLM_KV_BOUNCE_JIT) and wait one
        reply timeout. "grant" sets the write's bounce base and capacity; "retry" means the region
        is full right now; "no", "timeout" and "error" leave no base (the flow goes per-fragment).
        The request goes on the per-thread DEALER that later carries this flow's result, so the
        receiver always sees the request before the result."""
        from .bounce.core import JitVerdict

        nbytes = int(write_meta.sizes.sum())
        nonce_source = getattr(self, "_jit_nonce", None)
        if nonce_source is None:
            nonce_source = self._jit_nonce = itertools.count(1)
        try:
            dealer = self._get_or_connect_thread_dealer(write_meta.peer_endpoint)
            nonce = next(nonce_source)
            dealer.send(
                [
                    MessageType.BOUNCE_GRANT_REQUEST,
                    _GRANT_REQ.pack(
                        int(self._instance_rank),
                        int(write_meta.unique_rid),
                        int(write_meta.receiver_slice_id),
                        nbytes,
                        nonce,
                    ),
                ]
            )
            self._note_jit("ask")
            reply = self._await_bounce_grant(dealer, nonce)
        except (zmq.ZMQError, struct.error, ValueError) as e:
            logger.warning(
                f"[kv-bounce] jit: grant request failed for {write_meta.unique_rid} "
                f"slice={write_meta.slice_id}: {e}; using the per-fragment path"
            )
            return "error"
        if reply is None:
            logger.warning_once(
                "[kv-bounce] jit: no grant reply within "
                f"{_JIT_REPLY_TIMEOUT_S}s; this flow takes the per-fragment path",
                key="kv-bounce-jit-reply-timeout",
            )
            return "timeout"
        verdict, base, capacity = reply
        if verdict == JitVerdict.GRANT:
            write_meta.bounce_dst_base = base
            write_meta.bounce_dst_capacity = capacity
            return "grant"
        return "retry" if verdict == JitVerdict.RETRY else "no"

    def _jit_fallback(self, outcome: str) -> None:
        """Count a flow that takes the per-fragment path after asking (outcome: "budget" = RETRY
        until the wait budget ran out, "no", "timeout", "error", "shutdown")."""
        if outcome == "budget":
            logger.warning_once(
                "[kv-bounce] jit: receive region stayed full for the grant wait budget "
                "(TRTLLM_KV_BOUNCE_JIT_WAIT_MS); this flow takes the per-fragment path",
                key="kv-bounce-jit-wait-exhausted",
            )
        self._note_jit(f"fallback_{outcome}")

    def _request_bounce_grant(self, write_meta: WriteMeta) -> bool:
        """Ask for this writer's bounce slot, blocking this thread: RETRY is asked again every
        2 ms until the wait budget runs out. True on GRANT; otherwise the flow takes the
        per-fragment path. The worker loop parks instead (TRTLLM_KV_BOUNCE_JIT_PARK, default on);
        this loop is the parking-off path."""
        deadline = time.monotonic() + getattr(self, "_bounce_jit_wait_s", 0.0)
        while True:
            outcome = self._ask_bounce_grant_once(write_meta)
            if outcome == "grant":
                return True
            if outcome != "retry":
                self._jit_fallback(outcome)
                return False
            if time.monotonic() + _JIT_RETRY_SLEEP_S >= deadline:
                self._jit_fallback("budget")
                return False
            time.sleep(_JIT_RETRY_SLEEP_S)

    def _fetch_direct_store_pools(self, peer_endpoint: str) -> Optional[bytes]:
        """Ask the receiver for its cache pools' export payload (direct store), on this thread's
        DEALER. Returns None when it does not answer in time or exports nothing."""
        nonce = next(self._jit_nonce)
        dealer = self._get_or_connect_thread_dealer(peer_endpoint)
        dealer.send([MessageType.DIRECT_STORE_POOLS_REQUEST, _DIRECT_STORE_NONCE.pack(nonce)])
        deadline = time.monotonic() + _DIRECT_STORE_REPLY_TIMEOUT_S
        while True:
            remaining_ms = int((deadline - time.monotonic()) * 1000)
            if remaining_ms <= 0 or not dealer.poll(remaining_ms):
                return None
            message = dealer.receive()
            if len(message) != 3 or message[0] != MessageType.DIRECT_STORE_POOLS:
                logger.warning(
                    f"[kv-bounce] direct store: dropping unexpected reply {message[:1]!r}"
                )
                continue
            if _DIRECT_STORE_NONCE.unpack(message[1])[0] != nonce:
                continue
            return bytes(message[2]) or None

    def round_trip_peer_layer_group(
        self, peer_instance: str, peer_rank: int, self_lg: int
    ) -> Optional[tuple[int, bool]]:
        """KV round trip: the generation rank's layer group that this rank's layer group ``self_lg`` maps to, and
        whether that rank runs attention data parallelism; None when the peer is unknown."""
        try:
            peer_ri = self._registrar.get_peer_rank_info(peer_instance, peer_rank)
        except KeyError:
            return None
        for (s_lg, _), (p_lg, _) in self._registrar.get_pool_mapping(peer_ri).items():
            if s_lg == self_lg:
                return int(p_lg), bool(getattr(peer_ri.attention, "enable_attention_dp", False))
        return None

    def round_trip_build_return_meta(
        self,
        peer_instance: str,
        peer_rank: int,
        fa_lg: int,
        ctx_pages: np.ndarray,
        gen_pages: np.ndarray,
    ):
        """KV round trip: the copy that returns one generation rank's share of a moved chain into context pages.

        ``ctx_pages`` / ``gen_pages`` are page indices of the full-attention layer group ``fa_lg`` (this
        rank's numbering) and of its peer group, aligned by block. The pairs are those of the forward
        hand-off (same pool mapping, send ownership and mapper), run in reverse: source = generation
        addresses, destination = context addresses.

        Returns ``(src_ptrs, dst_ptrs, sizes, gen_device_id)``.

        Raises:
            ValueError: a page index is negative or the tables differ in length.
        """
        ctx_pages = np.asarray(ctx_pages, dtype=np.int64)
        gen_pages = np.asarray(gen_pages, dtype=np.int64)
        if ctx_pages.size != gen_pages.size:
            raise ValueError(
                f"KV round trip return: {ctx_pages.size} destination pages for {gen_pages.size} source pages"
            )
        if np.any(ctx_pages < 0) or np.any(gen_pages < 0):
            raise ValueError("KV round trip return: a block has no page on one side")
        peer_ri = self._registrar.get_peer_rank_info(peer_instance, peer_rank)
        targets = self._registrar.get_peer_overlap(peer_ri, peer_ri.dp_rank)
        extractor = self._registrar.self_extractor
        peer_extractor = self._registrar.peer_extractor(
            peer_ri.instance_name, peer_ri.instance_rank
        )
        from .kv_round_trip.inverse_map import collect_pairs

        gen_parts: list[np.ndarray] = []
        ctx_parts: list[np.ndarray] = []
        size_specs: list[tuple[int, int]] = []
        for (self_lg, self_pi), (peer_lg, peer_pi) in self._registrar.get_pool_mapping(
            peer_ri
        ).items():
            if self_lg != fa_lg or not self._registrar.should_send_pool(
                targets, peer_ri, self_lg, self_pi
            ):
                continue
            mapper = self._registrar.get_kv_map(peer_ri, (self_lg, self_pi), (peer_lg, peer_pi))
            collect_pairs(
                mapper.map(
                    extractor.extract(ctx_pages, self_lg, self_pi),
                    peer_extractor.extract(gen_pages, peer_lg, peer_pi),
                ),
                ctx_parts,
                gen_parts,
                size_specs,
            )
        if gen_parts:
            src = np.concatenate(gen_parts)
            dst = np.concatenate(ctx_parts)
            counts, values = zip(*size_specs)
            sizes = np.repeat(np.array(values, dtype=np.int64), counts)
        else:
            src = dst = sizes = np.zeros(0, dtype=np.int64)
        return src, dst, sizes, int(peer_ri.device_id)

    def round_trip_fa_pool_layout(
        self, fa_lg: int
    ) -> list[tuple[int, int, int, list[tuple[int, int]]]]:
        """KV round trip: the pools of layer group ``fa_lg``'s pool group (this rank's page table), each as
        ``(base address of slot 0, slot stride, slot bytes, byte ranges of the slot the layer
        group's views hold)``. Local-only roles are in no view, so their bytes are not listed."""
        page_table = self._registrar.self_extractor.page_table
        lg = page_table.layer_groups[int(fa_lg)]
        pools = page_table.pool_groups[int(lg.pool_group_idx)].pools
        held: list[list[tuple[int, int]]] = [[] for _ in pools]
        for view in lg.pool_views:
            for entry in view.buffer_entries:
                offset = int(entry["offset"])
                held[int(view.pool_idx)].append((offset, offset + int(entry["size"])))
        return [
            (int(pool.base_address), int(pool.slot_stride_bytes), int(pool.slot_bytes), held[i])
            for i, pool in enumerate(pools)
        ]

    def round_trip_pool_ranges(self) -> list[tuple[int, int]]:
        """KV round trip: ``(address, bytes)`` of this rank's cache pools (the ranges a return path exports or
        reads from, the same set the forward direct store exports)."""
        ri = self._registrar.self_rank_info
        return [
            (int(ptr), int(size))
            for ptr, size, _dev, _name in get_unique_pool_memory_descs(ri.page_table, ri.device_id)
        ]

    def round_trip_reply(self, send_id: Optional[bytes], msg_type: bytes, payload: bytes) -> None:
        """KV round trip: answer a request that reached this sender's listener, in line on its ROUTER (the
        listener thread owns the socket, and the KV round trip handlers run on it)."""
        if send_id is None:
            return
        self._messenger.send([msg_type, payload], recipient=send_id)

    def round_trip_peer_pools(self, instance_name: str, instance_rank: int, endpoint: str):
        """The direct-store fabric import of a generation rank's cache pools, importing it on
        first use on the calling thread; None when direct store is off or the import failed."""
        writer = getattr(self, "_direct_store", None)
        if writer is None:
            return None
        return writer.peer_pools(
            instance_name + str(instance_rank),
            lambda: self._fetch_direct_store_pools(endpoint),
        )

    def _try_direct_store(self, write_meta: WriteMeta) -> bool:
        """Store this writer's fragments straight into the receiver's pool. False means nothing was
        moved and the flow takes the existing path."""
        return self._direct_store.store(
            write_meta.peer_name,
            lambda: self._fetch_direct_store_pools(write_meta.peer_endpoint),
            write_meta.src_ptrs,
            write_meta.dst_ptrs,
            write_meta.sizes,
        )

    # ---- parking (a RETRY gives the worker thread back) ----

    def _park_flow(self, thread_idx: int, flow: _ParkedFlow) -> None:
        self._parked[thread_idx][(flow.write_meta.unique_rid, flow.write_meta.peer_rank)] = flow
        self._note_jit("park")

    def _unpark_flow(self, thread_idx: int, key: tuple, outcome: str, now: float) -> None:
        """Take a parked flow out (granted, or going per-fragment), finish its delivery, then run
        what waited behind it on its stream."""
        flow = self._parked[thread_idx].pop(key)
        self._note_jit("unpark", now - flow.parked_at)
        if outcome != "grant":
            self._jit_fallback(outcome)
        try:
            self._finish_kv_delivery(flow.write_meta, flow.session, flow.task, flow.timer)
        except Exception as e:
            logger.error(
                f"_process_task_queue[{thread_idx}]: unhandled exception for "
                f"unique_rid={flow.write_meta.unique_rid}: {e}"
            )
            flow.write_meta.task.fail(e)
        self._release_stream(thread_idx, key)

    def _serve_parked(self, thread_idx: int) -> Optional[float]:
        """Ask again for every parked flow whose retry is due, oldest park first. Returns the
        seconds until the next parked flow is due, or None if none is parked."""
        parked = self._parked[thread_idx]
        if not parked:
            return None
        for key in list(parked):
            flow = parked.get(key)
            if flow is None or flow.next_try > time.monotonic():
                continue
            outcome = self._ask_bounce_grant_once(flow.write_meta)
            flow.asks += 1
            now = time.monotonic()
            if outcome == "retry":
                if now + _JIT_RETRY_SLEEP_S < flow.deadline:
                    flow.next_try = now + _JIT_RETRY_SLEEP_S
                    continue
                outcome = "budget"
            self._unpark_flow(thread_idx, key, outcome, now)
        if not parked:
            return None
        return max(0.0, min(f.next_try for f in parked.values()) - time.monotonic())

    def _drain_parked(self, thread_idx: int) -> None:
        """Shutdown: every parked flow goes per-fragment now, then what waited behind it."""
        parked = self._parked[thread_idx]
        while parked:
            self._unpark_flow(thread_idx, next(iter(parked)), "shutdown", time.monotonic())

    def _release_stream(self, thread_idx: int, key: tuple) -> None:
        """Run the items that waited behind a stream's parked flow, in order, until one parks."""
        held = self._held[thread_idx]
        waiting = held.get(key)
        while waiting and key not in self._parked[thread_idx]:
            self._run_item(thread_idx, waiting.popleft())
        if waiting is not None and not waiting:
            held.pop(key, None)

    def _dispatch_item(self, thread_idx: int, item) -> None:
        """Run a queue item, or hold it behind its stream's parked flow (order within a stream)."""
        key = _flow_key(item)
        if key is not None and (key in self._parked[thread_idx] or key in self._held[thread_idx]):
            self._held[thread_idx].setdefault(key, deque()).append(item)
            return
        self._run_item(thread_idx, item)

    @staticmethod
    def _await_bounce_grant(dealer, nonce: int) -> Optional[tuple[int, int, int]]:
        """Wait one reply timeout for the grant that answers ``nonce``. Replies to an earlier
        request (a stale nonce) are dropped. Returns (verdict, base, capacity) or None."""
        deadline = time.monotonic() + _JIT_REPLY_TIMEOUT_S
        while True:
            remaining_ms = int((deadline - time.monotonic()) * 1000)
            if remaining_ms <= 0 or not dealer.poll(remaining_ms):
                return None
            message = dealer.receive()
            if len(message) != 2 or message[0] != MessageType.BOUNCE_GRANT:
                logger.warning(f"[kv-bounce] jit: dropping unexpected reply {message[:1]!r}")
                continue
            reply_nonce, verdict, base, capacity = _GRANT_REPLY.unpack(message[1])
            if reply_nonce != nonce:
                continue  # the late answer to an earlier attempt
            return int(verdict), int(base), int(capacity)

    def _get_result_dealer(
        self, endpoint: Optional[str], *, legacy_shared: bool = False
    ) -> ZMQMessenger:
        """Keep legacy early-failure routing outside the ownership bridge."""
        if legacy_shared and not self._enforce_physical_ownership:
            return self._get_or_connect_dealer(endpoint)
        return self._get_or_connect_thread_dealer(endpoint)

    def _submit_transfer(
        self,
        task: SendTaskBase,
        peer_rank: int,
        request: TransferRequest,
    ) -> tuple[bool, Optional[str]]:
        if not self._enforce_physical_ownership:
            status = self._agent.submit_transfer_requests(request)
            completed = status.wait()
            detail = None if completed else getattr(status, "last_status_str", lambda: None)()
            return completed, detail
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
            status = self._agent.submit_transfer_requests(request)
            task.record_backend_submission(peer_rank, status)
        except Exception as error:
            with self._ownership_poison_lock:
                self._ownership_poisoned = error
                task.mark_physical_operation_in_doubt(peer_rank)
            return False, str(error)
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

    def _process_task_queue(self, thread_idx: int):
        device_id = self._device_id
        torch.cuda.set_device(device_id)
        CUASSERT(cudart.cudaSetDevice(device_id))

        task_queue = self._send_task_queues[thread_idx]
        if len(getattr(self, "_parked", ())) <= thread_idx:  # a Sender built without __init__
            count = max(getattr(self, "_num_threads", 1), thread_idx + 1)
            self._parked = [OrderedDict() for _ in range(count)]
            self._held = [{} for _ in range(count)]
        try:
            while True:
                timeout = None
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
                    timeout = 0.01
                # Parked flows whose retry is due are asked again first; the queue is read only
                # until the next one is due.
                due_in = self._serve_parked(thread_idx)
                if due_in is not None:
                    timeout = due_in if timeout is None else min(timeout, due_in)
                try:
                    item = task_queue.get() if timeout is None else task_queue.get(timeout=timeout)
                except queue.Empty:
                    continue
                if item is None:
                    self._drain_parked(thread_idx)
                    break
                self._dispatch_item(thread_idx, item)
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

    def _run_item(self, thread_idx: int, write_meta) -> None:
        """Handle one worker queue item (a flow may park on a grant RETRY instead of finishing)."""
        if isinstance(write_meta, _SessionQuiescence):
            if not self._send_session_quiesced(write_meta):
                self._send_task_queues[thread_idx].put(write_meta)
                time.sleep(0.01)
            return
        if isinstance(write_meta, _DirectStoreFence):
            self._send_direct_store_fenced(write_meta)
            return
        if isinstance(write_meta, tuple):
            endpoint, message = write_meta[0], write_meta[1]
            try:
                self._get_or_connect_thread_dealer(endpoint).send(message)
            except Exception as e:
                logger.warning(f"failed to send transfer rejection: {e}")
            return
        try:
            if write_meta.meta_type == WriteMetaType.AUX:
                logger.debug(
                    "_process_task_queue[%d]: delivering aux task to agent: %s",
                    thread_idx,
                    write_meta,
                )
                self._deliver_aux_to_agent(write_meta)
            else:
                self._deliver_kv_to_agent(write_meta, thread_idx=thread_idx)
        except Exception as e:
            logger.error(
                f"_process_task_queue[{thread_idx}]: unhandled exception for "
                f"unique_rid={write_meta.unique_rid}: {e}"
            )
            write_meta.task.fail(e)

    def _retain_in_doubt_transfer(
        self,
        write_meta: WriteMeta,
        initial_report: list[bytes],
        send_slot_id: Optional[int] = None,
    ) -> None:
        thread_idx = hash((write_meta.unique_rid, write_meta.peer_rank)) % self._num_threads
        key = (write_meta.task, write_meta.peer_rank)
        if key in self._pending_settlements[thread_idx]:
            return
        pending = _PendingSettlement(write_meta, initial_report, send_slot_id)
        self._pending_settlements[thread_idx][key] = pending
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
                    if not meta.task.poll_in_doubt_physical_operation(meta.peer_rank):
                        continue
                    pending.backend_done = True
                if pending.send_slot_id is not None:
                    self._bounce.release_send(pending.send_slot_id)
                    pending.send_slot_id = None
                if meta.meta_type == WriteMetaType.AUX:
                    message = _make_aux_result_msg(
                        self._instance_rank, meta.unique_rid, AgentResult.FAILED_QUIESCED
                    )
                else:
                    message = _make_kv_result_msg(
                        self._instance_rank,
                        meta.unique_rid,
                        meta.receiver_slice_id,
                        True,
                        AgentResult.FAILED_QUIESCED,
                    )
                dealer.send(message)
            except Exception as error:
                # Sending may have escaped before raising. A duplicate settlement
                # is idempotent; losing the only remaining report is not safe.
                if not pending.report_error_logged:
                    logger.warning(f"Failed to report physical settlement; will retry: {error}")
                    pending.report_error_logged = True
                continue
            with meta.task.lock:
                if meta.meta_type == WriteMetaType.AUX:
                    meta.task._transfer_count += 1
                else:
                    meta.task.transferred_count += 1
            del pending_transfers[key]

    @staticmethod
    @nvtx_range("_make_agent_request")
    def _make_agent_request(write_meta: WriteMeta, device_id: int) -> "TransferRequest":
        if not (write_meta.src_ptrs.size == write_meta.dst_ptrs.size == write_meta.sizes.size):
            raise ValueError(
                f"Pointer/size mismatch for unique_rid={write_meta.unique_rid}: "
                f"{write_meta.src_ptrs.size=}, "
                f"{write_meta.dst_ptrs.size=}, "
                f"{write_meta.sizes.size=}"
            )
        n = write_meta.src_ptrs.size
        if write_meta.meta_type == WriteMetaType.AUX:
            src_dev, dst_dev, mem_type = 0, 0, MemoryType.DRAM
        else:
            if write_meta.dst_device_id is None:
                raise RuntimeError(
                    f"_make_agent_request: dst_device_id is None for KV transfer "
                    f"unique_rid={write_meta.unique_rid}"
                )
            src_dev, dst_dev, mem_type = device_id, write_meta.dst_device_id, MemoryType.VRAM

        if n == 0:
            src_memory_descs = MemoryDescs(mem_type, [])
            dst_memory_descs = MemoryDescs(mem_type, [])
        else:
            src_memory_descs = MemoryDescs.from_arrays_uniform_device(
                mem_type, write_meta.src_ptrs, write_meta.sizes, src_dev
            )
            dst_memory_descs = MemoryDescs.from_arrays_uniform_device(
                mem_type, write_meta.dst_ptrs, write_meta.sizes, dst_dev
            )

        # NOTE: TransferRequest moves (not copies) src/dst MemoryDescs internally.
        # After this call, src_memory_descs and dst_memory_descs are in a moved-from
        # state and must NOT be accessed again.
        return TransferRequest(
            TransferOp.WRITE, src_memory_descs, dst_memory_descs, write_meta.peer_name, None
        )

    @nvtx_range("_deliver_kv_to_agent")
    def _deliver_kv_to_agent(self, write_meta: WriteMeta, thread_idx: Optional[int] = None):
        assert write_meta.src_ptrs.size == write_meta.dst_ptrs.size == write_meta.sizes.size, (
            f"WriteMeta ptr/size mismatch for unique_rid={write_meta.unique_rid}"
        )

        owned = self._enforce_physical_ownership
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
            self._get_result_dealer(write_meta.peer_endpoint, legacy_shared=True).send(
                _make_kv_result_msg(
                    self._instance_rank,
                    write_meta.unique_rid,
                    write_meta.receiver_slice_id,
                    True,  # is_last_slice — ensures receiver resolves its task future
                    AgentResult.FAILED,
                )
            )
            return

        # Just-in-time grant: ask the receiver for this writer's slot before any send-slot reserve
        # or gather, so a waiting writer holds nothing. Without a grant the flow goes per-fragment.
        # On a worker with parking on, a RETRY parks the flow (it holds nothing) and the thread
        # serves other flows; the worker asks again and finishes it (_serve_parked). A writer with
        # the direct store on asks for no grant (the store needs no bounce slot).
        if (
            write_meta.bounce_jit
            and write_meta.src_ptrs.size > 0
            and getattr(self._bounce, "can_send", False)
            and getattr(self, "_direct_store", None) is None
        ):
            if thread_idx is not None and getattr(self, "_jit_park", False):
                started = time.monotonic()
                outcome = self._ask_bounce_grant_once(write_meta)
                deadline = started + getattr(self, "_bounce_jit_wait_s", 0.0)
                if outcome == "retry":
                    now = time.monotonic()
                    if now + _JIT_RETRY_SLEEP_S < deadline:
                        self._park_flow(
                            thread_idx,
                            _ParkedFlow(
                                write_meta,
                                session,
                                task,
                                timer,
                                started,
                                deadline,
                                now + _JIT_RETRY_SLEEP_S,
                            ),
                        )
                        return
                    outcome = "budget"
                if outcome != "grant":
                    self._jit_fallback(outcome)
            else:
                self._request_bounce_grant(write_meta)
        self._finish_kv_delivery(write_meta, session, task, timer)

    def _finish_kv_delivery(self, write_meta: WriteMeta, session, task, timer) -> None:
        """Build, submit and report one KV flow whose grant ask is settled (granted, or going
        per-fragment)."""
        from .bounce import build_send_request, encode_result_tail

        owned = self._enforce_physical_ownership
        agent_result = AgentResult.SUCCESS
        send_slot_id = None
        submitted_and_completed = False
        # Direct store: no grant, no send slot and no agent write; the result carries no tail, so
        # the receiver completes the slice as landed in place. Not used under physical ownership,
        # whose accounting tracks agent submissions.
        direct_stored = False
        if (
            getattr(self, "_direct_store", None) is not None
            and not owned
            and write_meta.meta_type == WriteMetaType.KV
            and write_meta.src_ptrs.size > 0
        ):
            if timer:
                timer.record_transfer_start(write_meta.peer_rank)
            try:
                direct_stored = self._try_direct_store(write_meta)
            except Exception as e:
                # A fault after the copy launched may have written part of the pages: fail the
                # slice rather than retry it on another path.
                logger.error(
                    f"_deliver_kv_to_agent: direct store failed for {write_meta.unique_rid} "
                    f"slice={write_meta.slice_id}: {e}"
                )
                task.fail(RuntimeError(f"direct store failed: {e}"))
                self._get_result_dealer(write_meta.peer_endpoint, legacy_shared=True).send(
                    _make_kv_result_msg(
                        self._instance_rank,
                        write_meta.unique_rid,
                        write_meta.receiver_slice_id,
                        True,  # is_last_slice — ensures receiver resolves its task future
                        AgentResult.FAILED,
                    )
                )
                return
            submitted_and_completed = direct_stored

        if write_meta.src_ptrs.size > 0 and not direct_stored:
            try:
                request, send_slot_id = build_send_request(
                    self._bounce,
                    write_meta,
                    lambda: Sender._make_agent_request(write_meta, device_id=self._device_id),
                )
            except Exception as e:
                # Don't let a gather fault escape: without a result the receiver would hang and its
                # region leak. Tell the receiver it failed and fail the local task instead.
                logger.error(
                    f"_deliver_kv_to_agent: failed to build the KV send request for "
                    f"{write_meta.unique_rid} slice={write_meta.slice_id}: {e}"
                )
                if owned:
                    task.retire_unsubmitted_physical_operation(write_meta.peer_rank)
                task.fail(RuntimeError(f"build_send_request failed: {e}"))
                self._get_result_dealer(write_meta.peer_endpoint, legacy_shared=True).send(
                    _make_kv_result_msg(
                        self._instance_rank,
                        write_meta.unique_rid,
                        write_meta.receiver_slice_id,
                        True,  # is_last_slice — ensures receiver resolves its task future
                        AgentResult.FAILED,
                    )
                )
                return
            if timer:
                timer.record_transfer_start(write_meta.peer_rank)
            transfer_finished = False
            try:
                transfer_finished, last_status = self._submit_transfer(
                    task, write_meta.peer_rank, request
                )
                if transfer_finished:
                    submitted_and_completed = True
                    del request
                if not transfer_finished:
                    agent_result = AgentResult.IN_DOUBT if owned else AgentResult.FAILED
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
            except _TransferNotSubmittedError as error:
                # Backend admission failed, so local resources are safe to retire.
                transfer_finished = True
                agent_result = AgentResult.FAILED
                task.fail(error)
            finally:
                if send_slot_id is not None and (not owned or transfer_finished):
                    self._bounce.release_send(send_slot_id)
        elif owned:
            task.retire_unsubmitted_physical_operation(write_meta.peer_rank)
        if timer:
            timer.record_transfer_end(write_meta.peer_rank)

        # Report every chunk so failures reach the receiver immediately.
        tail = (
            encode_result_tail(write_meta)
            if send_slot_id is not None and agent_result == AgentResult.SUCCESS
            else None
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
            transfer_size = int(write_meta.sizes.sum()) - int(write_meta.extra_bytes)
        result_msg = _make_kv_result_msg(
            self._instance_rank,
            write_meta.unique_rid,
            write_meta.receiver_slice_id,
            write_meta.is_last_slice,
            agent_result,
            transfer_size=transfer_size,
            tail=tail,
        )
        if agent_result == AgentResult.IN_DOUBT:
            self._retain_in_doubt_transfer(write_meta, result_msg, send_slot_id)
            return
        self._get_result_dealer(write_meta.peer_endpoint).send(result_msg)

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

    @nvtx_range("_deliver_aux_to_agent")
    def _deliver_aux_to_agent(self, write_meta: WriteMeta):
        owned = self._enforce_physical_ownership
        session = self._get_session(write_meta.unique_rid)
        if session is None:
            msg = f"_deliver_aux_to_agent: TxSession {write_meta.unique_rid} not found or already GC'd"
            logger.error(msg)
            if owned:
                write_meta.task.retire_unsubmitted_physical_operation(write_meta.peer_rank)
            write_meta.task.fail(RuntimeError(msg))
            return
        aux_task = session.aux_task
        assert aux_task is not None, f"aux_task is None for session {write_meta.unique_rid}"
        timer = aux_task._perf_timer
        if timer:
            timer.record_push_end(write_meta.peer_rank)

        agent_result = AgentResult.SUCCESS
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
                if not owned or session._claim_aux_terminal_result(write_meta.peer_rank):
                    self._get_result_dealer(write_meta.peer_endpoint).send(
                        _make_aux_result_msg(
                            self._instance_rank,
                            write_meta.unique_rid,
                            AgentResult.FAILED,
                        )
                    )
                return
            if timer:
                timer.record_transfer_start(write_meta.peer_rank)
            try:
                transfer_finished, last_status = self._submit_transfer(
                    aux_task, write_meta.peer_rank, request
                )
                if transfer_finished:
                    del request
                if not transfer_finished:
                    agent_result = AgentResult.IN_DOUBT if owned else AgentResult.FAILED
                    session.set_exception(f"aux transfer agent request failed: {last_status}")
            except _TransferNotSubmittedError as error:
                agent_result = AgentResult.FAILED
                aux_task.fail(error)
            if timer:
                timer.record_transfer_end(write_meta.peer_rank)
        elif owned:
            aux_task.retire_unsubmitted_physical_operation(write_meta.peer_rank)

        # An admitted operation normally makes this worker the only eligible
        # claimant. Keep the claim at the send boundary so future cleanup-path
        # changes cannot publish contradictory evidence.
        if not owned or session._claim_aux_terminal_result(write_meta.peer_rank):
            if agent_result == AgentResult.IN_DOUBT:
                self._retain_in_doubt_transfer(
                    write_meta,
                    _make_aux_result_msg(self._instance_rank, write_meta.unique_rid, agent_result),
                )
                return
            self._get_result_dealer(write_meta.peer_endpoint).send(
                _make_aux_result_msg(
                    self._instance_rank,
                    write_meta.unique_rid,
                    agent_result,
                )
            )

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
        if src_block_ids.size != dst_block_ids.size:
            raise ValueError(
                f"positional block tables differ in length: src={src_block_ids.size} "
                f"dst={dst_block_ids.size}; both sides must span the same prompt"
            )
        mask = (src_block_ids >= 0) & (dst_block_ids >= 0)
        if dst_start_block > 0:
            mask[:dst_start_block] = False
        idx = np.flatnonzero(mask)
        return src_block_ids[idx], dst_block_ids[idx]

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
        src_frag_parts: list[np.ndarray] = []
        dst_frag_parts: list[np.ndarray] = []
        # Instead of calling np.full() per region pair to build a size array and
        # then np.concatenate() all of them, we record (count, bytes_per_region)
        # tuples and construct the final sizes array with a single np.repeat().
        # For 48k+ items this avoids many small allocations in the hot loop.
        size_specs: list[tuple[int, int]] = []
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
            if not self._registrar.should_send_pool(targets, peer_ri, self_lg, self_pi):
                continue

            lg_info = extractor.page_table.layer_groups[self_lg]
            src_block_ids = src_block_ids_per_groups[self_lg]
            dst_block_ids = dst_block_ids_per_groups[peer_lg]

            # Extract regions: STATE = per-layer ptrs, PAGED = per-block ptrs
            if lg_info.kind == CacheKind.STATE:
                if src_block_ids.size == 0 or dst_block_ids.size == 0:
                    continue
                if not MambaPolicy.is_paired(self._registrar.self_rank_info, peer_ri):
                    continue
                src_region = extractor.extract_slot(int(src_block_ids[0]), self_lg, self_pi)
                dst_region = peer_extractor.extract_slot(int(dst_block_ids[0]), peer_lg, peer_pi)
            else:
                src_block_ids = np.asarray(src_block_ids, dtype=np.int64)
                dst_block_ids = np.asarray(dst_block_ids, dtype=np.int64)
                if peer_ri.cp_size > 1 and self_ri.cp_size == 1:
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
                src_block_ids, dst_block_ids = Sender._pair_ordinals(
                    src_block_ids, dst_block_ids, dst_start_block=dst_start_block
                )
                if src_block_ids.size == 0:
                    continue
                src_region = extractor.extract(src_block_ids, self_lg, self_pi)
                dst_region = peer_extractor.extract(dst_block_ids, peer_lg, peer_pi)

            # Map and collect fragments (same for all layer types)
            mapper = self._registrar.get_kv_map(peer_ri, (self_lg, self_pi), (peer_lg, peer_pi))
            region_pair = mapper.map(src_region, dst_region)
            region_pairs = region_pair if isinstance(region_pair, list) else [region_pair]
            for rp in region_pairs:
                src_frag_parts.append(rp.src.memory.ptrs)
                dst_frag_parts.append(rp.dst.memory.ptrs)
                size_specs.append((rp.src.memory.ptrs.size, rp.src.memory.bytes_per_region))

        if src_frag_parts:
            src_frags = np.concatenate(src_frag_parts)
            dst_frags = np.concatenate(dst_frag_parts)
            # Build the kv_sizes array in one shot: np.repeat expands each
            # bytes_per_region value by its count, e.g.:
            #   values=[4096, 8192], counts=[100, 200]
            #   → [4096]*100 ++ [8192]*200
            counts, values = zip(*size_specs)
            kv_sizes = np.repeat(np.array(values, dtype=np.int64), counts)
        else:
            src_frags = np.array([], dtype=np.int64)
            dst_frags = np.array([], dtype=np.int64)
            kv_sizes = np.array([], dtype=np.int64)

        extra_bytes = 0
        if req_info.dflash_state is not None and task._chunk.is_last:
            frag = self._dflash_state_fragment(task._unique_rid, req_info, expected_transfers)
            if frag is not None:
                # Cut into pieces no larger than the largest KV fragment: the bounce gather/scatter
                # launches (fragments x pieces of the largest one), so one 42 MB fragment among
                # 64 KB ones would inflate that grid by ~600x. Pieces stay 16-byte multiples.
                p_src, p_dst, p_sizes = self._dflash_pieces(
                    *frag, int(kv_sizes.max()) if kv_sizes.size else int(frag[2])
                )
                src_frags = np.concatenate([src_frags, p_src])
                dst_frags = np.concatenate([dst_frags, p_dst])
                kv_sizes = np.concatenate([kv_sizes, p_sizes])
                extra_bytes = int(frag[2])

        if timer:
            timer.record_prepare_args_end(peer_ri.instance_rank)
            timer.record_transfer_sizes(peer_ri.instance_rank, int(kv_sizes.sum()), dst_frags.size)

        return WriteMeta(
            task=task,
            src_ptrs=src_frags,
            dst_ptrs=dst_frags,
            sizes=kv_sizes,
            extra_bytes=extra_bytes,
            dst_device_id=dst_device_id,
            expected_transfers=expected_transfers,
            peer_name=peer_ri.instance_name + str(peer_ri.instance_rank),
            peer_rank=peer_ri.instance_rank,
            peer_endpoint=peer_ri.self_endpoint,
            unique_rid=task._unique_rid,
            slice_id=task.slice_id,
            receiver_slice_id=req_info.slice_id if req_info.slice_id is not None else 0,
            is_last_slice=task._chunk.is_last,
            bounce_dst_base=req_info.bounce_dst_base,
            bounce_dst_capacity=req_info.bounce_dst_capacity,
            bounce_jit=req_info.bounce_jit,
        )

    @staticmethod
    def _dflash_pieces(src: int, dst: int, nbytes: int, max_piece: int):
        """One contiguous range as pieces of at most ``max_piece`` bytes (16-byte multiples)."""
        piece = max(16, min(int(max_piece), int(nbytes)) // 16 * 16)
        offs = np.arange(0, int(nbytes), piece, dtype=np.int64)
        return int(src) + offs, int(dst) + offs, np.minimum(piece, int(nbytes) - offs)

    @staticmethod
    def _dflash_state_fragment(unique_rid: int, req_info: RecvReqInfo, expected_transfers: int):
        """(src, dst, nbytes) of the DFlash drafter state for this request's last KV slice, or None.

        Only a one-writer pairing carries it (attention DP on both sides, or TP 1 per DP group):
        with several context ranks writing one generation rank, each would write the whole slot.
        """
        st = _dflash_state()
        if st is None:
            return None
        if expected_transfers != 1:
            st.counters["ctx_multi_writer_skipped"] += 1
            st._fail_once(
                "multi",
                f"DFlash disagg state: {expected_transfers} context ranks write one generation "
                "rank; the drafter state is not sent (needs one writer per request)",
            )
            return None
        return st.fragment(unique_rid, req_info.dflash_state)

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
                if not self._enforce_physical_ownership:
                    raise
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error

    def _dispatch_task_to_peer(self, task: KVSendTask | AuxSendTask, info: RecvReqInfo) -> None:
        owned = False
        if self._enforce_physical_ownership:
            admission = self._begin_task_operation(task, info.instance_rank)
            if admission is None:
                return
            if not admission:
                self._send_failed_task_result_to_receiver(task, info)
                return
            owned = True
        try:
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
                case MessageType.REGISTER_RANK_INFO:
                    try:
                        self._register_peer_rank(send_id, msg)
                    except Exception as e:
                        logger.error(f"Sender: error handling REGISTER_RANK_INFO: {e}")
                case MessageType.CANCEL_SESSION:
                    try:
                        self._handle_cancel_session(msg)
                    except Exception as e:
                        logger.error(f"Sender: error handling CANCEL_SESSION: {e}")
                case MessageType.PREFIX_PULL if self._prefix_pull_handler is not None:
                    try:
                        self._prefix_pull_handler(msg[1])
                    except Exception as e:
                        logger.error(f"Sender: error handling PREFIX_PULL: {e}")
                case msg_type if self._round_trip_listener is not None and msg_type.startswith(
                    MessageType.KV_ROUND_TRIP_PREFIX
                ):
                    try:
                        self._round_trip_listener(
                            msg_type, msg[1] if len(msg) > 1 else b"", send_id
                        )
                    except Exception as e:
                        logger.error(f"Sender: error handling {msg_type!r}: {e}")
                case (
                    MessageType.KV_ROUND_TRIP_RETURN_READY
                    | MessageType.KV_ROUND_TRIP_RETURN_DROP
                    | MessageType.KV_ROUND_TRIP_RETURN_ABORT
                ):
                    try:
                        self._round_trip_fence_unserved(msg[0], msg[1] if len(msg) > 1 else b"")
                    except (ValueError, struct.error, zmq.ZMQError) as e:
                        logger.error(
                            f"Sender: error answering {msg[0]!r} without KV round trip: {e}"
                        )
                case _:
                    logger.error(f"Sender received unknown message type: {msg[0]}")

        self._messenger.start_listener(handle_message)

    def _round_trip_fence_unserved(self, msg_type: bytes, payload: bytes) -> None:
        """Listener thread, KV round trip off on this rank: a generation rank that tracks a request it received
        from here waits for an answer to its READY, DROP or ABORT. This rank holds no record and no
        copy of its pages, so it answers FENCED and the generation rank closes the cache at once."""
        from .kv_round_trip.records import MSG_FENCED, unserved_fence

        reply = unserved_fence(msg_type, payload, self._instance_rank)
        if reply is None:
            return
        endpoint, fenced = reply
        self._get_or_connect_dealer(endpoint).send([MSG_FENCED, fenced])

    def _register_peer_rank(self, _send_id: bytes, message: list[bytes]):
        if self._shutdown_requested:
            return
        torch.cuda.set_device(self._device_id)
        CUASSERT(cudart.cudaSetDevice(self._device_id))
        ri: RankInfo = RankInfo.from_bytes(message[1])
        agent_name = ri.instance_name + str(ri.instance_rank)
        logger.debug(f"Loading remote transfer agent descriptor for peer '{agent_name}'")
        # NIXL serializes descriptor load against submit internally. This lock
        # only closes the local load-vs-shutdown window; active transfers do
        # not need to drain before a new peer is registered.
        with self._loaded_remote_agents_lock:
            if self._shutdown_requested:
                return
            self._registrar.register(ri.instance_name, ri.instance_rank, ri)
            self._agent.load_remote_agent(
                agent_name,
                ri.transfer_engine_info,
            )
            self._loaded_remote_agents.add(agent_name)
        logger.debug(
            f"Completed handling REGISTER_RANK_INFO for instance='{ri.instance_name}', rank={ri.instance_rank}"
        )

    def _handle_cancel_session(self, message: list[bytes]):
        unique_rid = int(message[1])
        session = None
        with self._sessions_lock:
            session = self._get_session(unique_rid)
            if session is None or self._enforce_physical_ownership:
                # Parked with the peer as who asked: the session built afterwards reads its
                # cancellation from here, and an id on its own would read as a local cancel.
                if self._enforce_physical_ownership:
                    self._pre_cancelled_rids.setdefault(unique_rid, True)
                else:
                    self._pre_cancelled_rids[unique_rid] = True
        if session is not None:
            if self._enforce_physical_ownership:
                session.cancel_local(by_peer=True)
            else:
                session.cancel(by_peer=True)
        if self._enforce_physical_ownership and len(message) == 4:
            # Routing is carried by CANCEL itself, not by expiring REQUEST_DATA.
            self._queue_session_quiescence(unique_rid, message[2].decode(), int(message[3]))
        elif getattr(self, "_direct_store", None) is not None and len(message) == 4:
            self._queue_direct_store_fence(unique_rid, message[2].decode(), int(message[3]))

    def _queue_direct_store_fence(
        self, unique_rid: int, instance_name: str, instance_rank: int
    ) -> None:
        """Queue the direct-store fence for one receiver rank behind that rank's queued stores.

        Called after the session was cancelled (or the cancellation parked for a session not yet
        built), so no store of this request can start once the fence is reached.
        """
        try:
            endpoint = self._registrar.get_peer_rank_info(
                instance_name, instance_rank
            ).self_endpoint
        except Exception as e:
            # A receiver that never registered was never written to; it waits out its deadline.
            logger.warning(
                f"[kv-bounce] direct store: no endpoint to fence rid={unique_rid} for "
                f"{instance_name}{instance_rank}: {e}"
            )
            return
        with self._sessions_lock:
            if self._shutdown_requested:
                return
            # The same queue Sender._enqueue picks for this (request, receiver rank).
            thread_idx = hash((unique_rid, instance_rank)) % self._num_threads
            self._send_task_queues[thread_idx].put(
                _DirectStoreFence(unique_rid, instance_rank, endpoint)
            )

    def _send_direct_store_fenced(self, marker: _DirectStoreFence) -> None:
        """Tell the receiver that no store of this request into it can still run or start."""
        try:
            self._get_or_connect_thread_dealer(marker.endpoint).send(
                [
                    MessageType.DIRECT_STORE_FENCED,
                    str(marker.unique_rid).encode("ascii"),
                    self.endpoint.encode(),
                ]
            )
        except Exception as e:
            logger.warning(
                f"[kv-bounce] direct store: failed to fence rid={marker.unique_rid} at "
                f"{marker.endpoint}: {e}"
            )

    def _queue_session_quiescence(
        self, unique_rid: int, instance_name: str, instance_rank: int
    ) -> None:
        """Queue proof on the same worker/socket as this peer's piece results."""
        endpoint = self._registrar.get_peer_rank_info(instance_name, instance_rank).self_endpoint
        key = (unique_rid, instance_rank)
        with self._sessions_lock:
            if self._shutdown_requested or key in self._pending_session_quiescence:
                return
            marker = _SessionQuiescence(unique_rid, instance_rank, endpoint)
            self._pending_session_quiescence[key] = marker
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
        thread_idx = hash(key) % self._num_threads
        if any(
            pending.write_meta.unique_rid == marker.unique_rid
            and pending.write_meta.peer_rank == marker.peer_rank
            for pending in self._pending_settlements[thread_idx].values()
        ):
            return False
        try:
            self._get_or_connect_thread_dealer(marker.endpoint).send(
                [
                    MessageType.SESSION_QUIESCED,
                    str(self._instance_rank).encode("ascii"),
                    str(marker.unique_rid).encode("ascii"),
                ]
            )
        except Exception as error:
            logger.warning(f"Failed to acknowledge fenced session {marker.unique_rid}: {error}")
            return False
        with self._sessions_lock:
            self._pending_session_quiescence.pop(key, None)
        return True

    @nvtx_range("_respond_with_kv")
    def _respond_with_kv(self, _send_id: bytes, message: list[bytes]):
        # _sessions_lock prevents a race between session lookup and req_info save.
        # session.lock atomically saves peer info and snapshots tasks against send().
        info: RecvReqInfo = RecvReqInfo.from_bytes(message[1])
        with self._sessions_lock:
            session = self._get_session(info.unique_rid)
            fenced = (
                self._enforce_physical_ownership and info.unique_rid in self._pre_cancelled_rids
            )
            if session is None and not fenced:
                self._save_peer_req_info(info)
                return
        if fenced:
            self._queue_session_quiescence(info.unique_rid, info.instance_name, info.instance_rank)
            return
        assert session is not None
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
                    include_aux = terminal and bool(
                        session._claim_unsubmitted_aux_failures_locked((info,))
                    )
            if tasks is None:
                self._send_failed_result_to_receiver(info, include_aux=include_aux)
                return
            if terminal:
                self._send_failed_result_to_receiver(info, include_aux=include_aux)
                return
        for task in tasks:
            self._dispatch_task_to_peer(task, info)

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
                    AgentResult.FAILED,
                )
            ]
            if include_aux:
                messages.append(
                    _make_aux_result_msg(
                        self._instance_rank,
                        info.unique_rid,
                        AgentResult.FAILED,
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
                receiver_slice_id = info.slice_id if info.slice_id is not None else 0
                message = _make_kv_result_msg(
                    self._instance_rank,
                    info.unique_rid,
                    receiver_slice_id,
                    True,
                    AgentResult.FAILED,
                )
            else:
                with self._sessions_lock:
                    session = self._get_session(info.unique_rid)
                if session is not None and not session._claim_aux_terminal_result(
                    info.instance_rank
                ):
                    return
                message = _make_aux_result_msg(
                    self._instance_rank,
                    info.unique_rid,
                    AgentResult.FAILED,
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
        messages: Iterable[list[bytes]],
        *,
        defer_to_worker: bool,
    ) -> None:
        if defer_to_worker or self._enforce_physical_ownership:
            # Listener-side rejection must share the worker's ordered stream;
            # it cannot overtake an ambiguous write's pending IN_DOUBT report.
            key = (info.unique_rid, info.instance_rank)
            thread_idx = hash(key) % self._num_threads
            for message in messages:
                self._send_task_queues[thread_idx].put((endpoint, message, key))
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
        self._remove_req_info(unique_rid)

    def send_cancel_to_receivers(self, unique_rid: int) -> None:
        """Notify all receivers involved in this session to cancel."""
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
                self._get_or_connect_dealer(peer_ri.self_endpoint).send(
                    [MessageType.CANCEL_SESSION, str(unique_rid).encode("ascii")]
                )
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
            if self._enforce_physical_ownership and self._sessions:
                raise RuntimeError("Sender refuses shutdown while transfer ownership is active")
            if any(self._pending_settlements):
                raise RuntimeError("Sender refuses shutdown while settlement reports are pending")
            self._shutdown_requested = True

        self._messenger.stop()

        for q in self._send_task_queues:
            q.put(None)
        for t in self._worker_threads:
            t.join(timeout=5)
        if getattr(self, "_direct_store", None) is not None:
            if any(t.is_alive() for t in self._worker_threads):
                # A worker may still be inside a copy through the mappings; keep them mapped.
                logger.warning(
                    "[kv-bounce] direct store: a sender worker is still running at shutdown; "
                    "the receivers' cache pools stay mapped"
                )
            else:
                self._direct_store.close()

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
    ):
        super().__init__(sender, SessionArgsBase(params, prompt_len=prompt_len))
        self._timeout_s = timeout_s
        self._overall_timeout_s = overall_timeout_s
        self._deadline_monotonic_s: Optional[float] = None
        self._need_aux = params.schedule_style == DisaggScheduleStyle.GENERATION_FIRST
        self._enforce_physical_ownership = getattr(sender, "_enforce_physical_ownership", False)
        self._sender: Sender  # narrow base class type for Pylance
        self.request_id = request_id
        self._retirement = None
        if retirement_watchdog is not None:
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
        self.kv_tasks = []
        self.aux_task = None
        self._reported_aux_peer_ranks: set[int] = set()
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
        params = self._base_args.params
        if params.disagg_request_id is not None:
            return params.disagg_request_id
        # ctx_request_id is set on gen-side requests to the ctx server's request ID,
        # which matches the key the ctx TxSession registered under.  Fall back to
        # the local request_id only when neither field is available.
        if params.ctx_request_id is not None:
            return params.ctx_request_id
        return self.request_id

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
                self._deadline_monotonic_s = time.monotonic() + overall_timeout_s
            params = self._base_args.params
            slice_id = len(self.kv_tasks)
            task = KVSendTask(
                chunk,
                params,
                slice_id,
                prompt_len=self._base_args.prompt_len,
            )
            task._unique_rid = self.disagg_request_id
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
        if not self._enforce_physical_ownership or not self._need_aux:
            return []
        claimed = []
        for info in req_infos:
            peer_rank = info.instance_rank
            if self.aux_task is not None and self.aux_task.has_started_physical_operation(
                peer_rank
            ):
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

    def _report_unsubmitted_aux_failures(self, req_infos: list[RecvReqInfo]) -> None:
        for info in req_infos:
            self._sender._send_aux_result_to_receiver(info, AgentResult.FAILED)

    def pack_aux(self, request: LlmRequest) -> None:
        """Fill the aux buffer slot with token data from the given request."""
        assert self._aux_buffer is not None, "No aux_buffer set for this session"
        assert self.aux_slot is not None, "No aux_slot set for this session"
        self._aux_buffer.fill_slot(self.aux_slot, request)

    def is_completed(self) -> bool:
        """Non-blocking check: has the transfer completed successfully?"""
        return self.status is SessionStatus.TRANSFERRED and (
            not getattr(self, "_enforce_physical_ownership", False) or self.resources_drained()
        )

    def has_failed(self) -> bool:
        """Non-blocking check: has the transfer failed or been cancelled?"""
        if self.status in (SessionStatus.ERROR, SessionStatus.CANCELLED):
            return True
        if any(task.status == TaskStatus.ERROR for task in self.kv_tasks):
            return True
        return self.aux_task is not None and self.aux_task.status == TaskStatus.ERROR

    def resources_drained(self) -> bool:
        if not getattr(self, "_enforce_physical_ownership", False):
            return not any(task.status == TaskStatus.TRANSFERRING for task in self.kv_tasks)
        retirement = getattr(self, "_retirement", None)
        if retirement is not None and not retirement.can_retire():
            return False
        tasks = self.kv_tasks + ([self.aux_task] if self.aux_task is not None else [])
        return all(task.resources_drained for task in tasks)

    def _failed_wait_result(self) -> Optional[WaitResult]:
        return (
            None
            if getattr(self, "_enforce_physical_ownership", False) and not self.resources_drained()
            else WaitResult.FAILED
        )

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

    def cancel_local(self, by_peer: bool = False, *, report_unsubmitted_aux: bool = True) -> bool:
        aux_failures: list[RecvReqInfo] = []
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
            exc = RuntimeError(f"TxSession {self.disagg_request_id} cancelled")
            for task in self.kv_tasks:
                if task.status == TaskStatus.INIT:
                    task.fail(exc)
            if self.aux_task is not None and self.aux_task.status == TaskStatus.INIT:
                self.aux_task.fail(exc)
            req_infos = list((self._sender._get_req_info(self.disagg_request_id) or {}).values())
            if report_unsubmitted_aux:
                aux_failures = self._claim_unsubmitted_aux_failures_locked(req_infos)
        self._report_unsubmitted_aux_failures(aux_failures)
        return True

    def has_transferring_tasks(self) -> bool:
        """True if any KV or auxiliary task is currently mid-write.

        cancel_request() must return False while this is True.
        """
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
                    self._deadline_monotonic_s = time.monotonic() + overall_timeout_s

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
        with self.lock:
            if self._closed:
                return True
            if getattr(self, "_enforce_physical_ownership", False) and not self.resources_drained():
                return False
            retirement = getattr(self, "_retirement", None)
            if retirement is not None and not retirement.close():
                return False
            self._closed = True
        if self._aux_buffer is not None and self.aux_slot is not None:
            self._aux_buffer.free_slot(self.aux_slot)
            self.aux_slot = None
        st = _dflash_state()
        if st is not None:
            st.release_sent(self.disagg_request_id)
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
        self._ownership_state_lock: Optional[threading.Lock] = None

    def fail(self, exc: Exception) -> None:
        self._logical_outcomes.fail(exc)
        if self._ownership_state_lock is None:
            self._exception = exc
            self.status = TaskStatus.ERROR
            self._event.set()
            return
        with self._ownership_state_lock:
            self._exception = exc
            self.status = TaskStatus.ERROR
            self._event.set()

    def complete(self) -> None:
        if self._ownership_state_lock is None:
            self._logical_outcomes.complete(self._logical_index)
            self.status = TaskStatus.TRANSFERRED
            self._event.set()
            return
        with self._ownership_state_lock:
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
            self._ownership_state_lock = threading.Lock()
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

    def record_writer_result(
        self,
        peer_rank: int,
        succeeded: bool,
        *,
        wait_for_local_completion: bool,
    ) -> tuple[bool, bool]:
        return self._get_physical_owner().record_writer_result(
            peer_rank,
            succeeded,
            wait_for_local_completion=wait_for_local_completion,
        )

    def finish_local_completion(self) -> None:
        self._get_physical_owner().finish_local_completion()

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


class Receiver(ReceiverBase):
    # Set by TransferWorker.set_prefix_pull_handlers; called on the listener thread.
    _prefix_pull_handler: Optional[Callable[[bytes], None]] = None
    # KV round trip (TRTLLM_KV_ROUND_TRIP=1), set by native/kv_round_trip/runtime.py: the listener-thread handler of
    # KV_ROUND_TRIP_* messages, and the executor-thread hook that tracks a dispatched receive and returns the return
    # path its request info carries (None: the receive does not opt in).
    _round_trip_listener: Optional[Callable[[bytes, bytes, bytes], None]] = None
    _round_trip_on_dispatch: Optional[Callable[..., Optional[str]]] = None

    def __init__(
        self,
        peer_registrar: PeerRegistrar,
        agent: BaseTransferAgent,
        bounce=None,
        enforce_physical_ownership: bool = False,
        retirement_watchdog: Optional[RetirementWatchdog] = None,
    ):
        self._registrar = peer_registrar
        self._agent = agent
        self._bounce = bounce
        # Opt-in just-in-time per-writer grant (TRTLLM_KV_BOUNCE_JIT); the receiver decides it.
        self._bounce_jit = False
        if getattr(bounce, "enabled", False):
            from .bounce.config import bounce_jit_from_env

            self._bounce_jit = bounce_jit_from_env()
        # Opt-in direct store (TRTLLM_KV_BOUNCE_DIRECT_STORE): export this worker's cache pools to
        # the context writers on request, built once on the first request.
        from .bounce.direct_store import direct_store_from_env

        self._direct_store_export = direct_store_from_env()
        self._direct_store_payload: Optional[bytes] = None
        # Internal component gate only. Production wiring is added after the
        # complete Phase 1 ownership path is available and qualified.
        self._enforce_physical_ownership = enforce_physical_ownership
        self._retirement_watchdog = retirement_watchdog
        self._dealers = {}
        self._sender_ep_instance_map = {}
        # info_endpoint -> diagnostic message for peers that failed the
        # compatibility check. Requests targeting such a peer fail fast
        # without re-validating. Executor-thread-only access, no lock (same
        # discipline as _sender_ep_instance_map).
        self._incompatible_peers: dict[str, str] = {}
        # Exact PP fan-in layout per (peer instance, dp rank): each writer's bytes per block and
        # layer group (TRTLLM_KV_BOUNCE_PP_UNEVEN_FANIN). None caches "cannot compute".
        self._pp_fanin_writer_block_bytes_cache: dict[tuple, Optional[list[list[int]]]] = {}

        self._messenger = ZMQMessenger(mode="ROUTER")
        self._sessions = {}  # unique_rid -> RxSession
        self._sessions_lock = threading.Lock()  # Protects _sessions and _pre_cancelled_rids
        # unique_rid -> whether the peer asked, for cancels that arrive before the session exists.
        # Who asked is not recoverable from the id alone, and the two differ: a peer's cancel is a
        # transfer error, our own side's is an ordinary end.
        self._pre_cancelled_rids: dict[int, bool] = {}
        self._shutdown = False
        self._ownership_admission_lock = threading.Lock()
        self._ownership_poisoned: Optional[Exception] = None

        self._start_listener()
        logger.info(f"Receiver init with endpoint: {self._messenger.endpoint}")

    @property
    def endpoint(self):
        return self._messenger.endpoint

    def shutdown(self):
        watchdog = getattr(self, "_retirement_watchdog", None)
        if watchdog is not None:
            watchdog.request_shutdown()
            watchdog.require_retired()
        with self._sessions_lock:
            if self._shutdown:
                return
            if self._enforce_physical_ownership and self._sessions:
                raise RuntimeError("Receiver refuses shutdown while transfer ownership is active")
            self._shutdown = True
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

    def setup_session(self, rx_session: RxSessionBase):
        release_admission = None
        if getattr(rx_session, "_enforce_physical_ownership", False):
            release_admission = self._acquire_ownership_admission()
        pre_cancel = False
        cancelled_by_peer = False
        try:
            with self._sessions_lock:
                if self._shutdown:
                    raise RuntimeError("cannot create an RxSession after Receiver shutdown")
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
        st = _dflash_state()
        dflash_state = st.receive_slot(task._unique_rid) if st is not None else None
        # Receiver's cached prefix is implicit in block_ids size; sender derives dst_start.
        return RecvReqInfo(
            sender_req_id=sender_req_id,
            instance_name=self_ri.instance_name,
            instance_rank=self_ri.instance_rank,
            block_ids_per_layer_groups=task._chunk.block_ids_per_layer_groups,
            unique_rid=task._unique_rid,
            dst_start_token=None,
            aux_slot=task._aux_slot,
            slice_id=task.slice_id,
            dflash_state=dflash_state,
        )

    @staticmethod
    def _fanin_bounce_safe(
        overlap: PeerOverlap,
        peer_ri: RankInfo,
        receiver_page_table: Optional[KVCachePageTable],
        allow_uneven_pp: bool = False,
    ) -> bool:
        """Whether multi-writer bounce's equal total//num_writers split is valid for this overlap.
        The split assumes every writer contributes the same size, which holds when:
          * every head duplication factor is 1, on both sides, rank-wide and in each matched view
            pair (target and draft views may replicate heads differently) -- else some ranks don't
            send KV yet still count in expected_transfers, so the live writers overflow their slots;
          * the PP layer split is even -- a single PP stage (overlap_pp_size <= 1) is trivially fine;
            for PP fan-in, every overlapping stage must hold the same number of layers
            (peer_ri.layer_num_per_pp all-equal) or per-writer sizes differ. If that full per-stage
            list isn't available (shorter than the fan-in degree), be conservative and fall back.
        Otherwise fall back to the per-fragment path (correct, just not coalesced).
        Equal layer count means equal bytes only when the per-block sizes match; for PP fan-in
        (writers_split_layers) reserve() rejects the mismatched case, so this only needs the count
        to split evenly. ``allow_uneven_pp`` skips only the even-split check, for a caller that
        gives reserve() an exact per-writer layout instead."""
        # Any duplicated head, rank-wide or in a single view pair, leaves some
        # writers without a share (sender side) or doubles one (receiver side).
        rank_factors = (overlap.duplicate_head_factor, overlap.peer_duplicate_head_factor)
        view_factors = getattr(overlap, "view_duplicate_head_factors", {}).values()
        if any(factor != 1 for factor in rank_factors) or any(
            factor != 1 for pair in view_factors for factor in pair
        ):
            return False
        if overlap.overlap_pp_size > 1 and not allow_uneven_pp:
            lpp = getattr(peer_ri, "layer_num_per_pp", None)
            if not lpp or len(lpp) < overlap.overlap_pp_size or len(set(lpp)) != 1:
                return False
        # Replicated pools (e.g. MiniMax M3 index-key) are sent by one elected
        # fan-in owner only, so with multiple writers their contributions
        # differ in size and the equal split is invalid. Inspect both endpoints:
        # a masked PP stage may advertise no replicated view even though another
        # stage owns one that is visible in the receiver's page table.
        if len(overlap.ranks) > 1:
            for page_table in (peer_ri.page_table, receiver_page_table):
                if page_table is None:
                    continue
                for layer_group in page_table.layer_groups:
                    for pool_view in getattr(layer_group, "pool_views", ()):
                        if pool_view.mapper_kind == MapperKind.REPLICATED:
                            return False
        return True

    @staticmethod
    def _compute_pp_fanin_writer_block_bytes(
        overlap: PeerOverlap,
        peer_ri: RankInfo,
        receiver_page_table: Optional[KVCachePageTable],
    ) -> Optional[list[list[int]]]:
        """Each PP fan-in writer's bytes per block for every receiver layer group, or None.

        Only for a pure PP fan-in: every writer is a different context stage that sends the
        receiver's whole head share of its own layers (no TP or CP split among the writers). The
        bytes of a writer are the receiver's per-layer block bytes summed over the global layers
        in that stage's range of ``peer_ri.layer_num_per_pp``."""
        from .bounce.core import pp_fanin_writer_block_bytes
        from .bounce.impl import layer_bytes_per_group

        if receiver_page_table is None or overlap.overlap_pp_size <= 1:
            return None
        if overlap.overlap_tp_size > 1 or overlap.overlap_cp_size > 1:
            return None
        lpp = list(getattr(peer_ri, "layer_num_per_pp", None) or [])
        if len(lpp) != peer_ri.pp_size:
            return None
        ranks_per_stage = peer_ri.tp_size * peer_ri.cp_size
        writer_stages = [rank // ranks_per_stage for rank in overlap.ranks]
        if len(set(writer_stages)) != len(writer_stages):
            return None
        return pp_fanin_writer_block_bytes(
            layer_bytes_per_group(receiver_page_table), writer_stages, lpp
        )

    def _pp_fanin_writer_block_bytes(
        self, overlap: PeerOverlap, peer_ri: RankInfo, sender_dp_rank: int
    ) -> Optional[list[list[int]]]:
        key = (peer_ri.instance_name, sender_dp_rank)
        if key not in self._pp_fanin_writer_block_bytes_cache:
            self._pp_fanin_writer_block_bytes_cache[key] = (
                self._compute_pp_fanin_writer_block_bytes(
                    overlap, peer_ri, self._registrar.self_extractor.page_table
                )
            )
        return self._pp_fanin_writer_block_bytes_cache[key]

    def _get_mamba_slot(self, req_info: RecvReqInfo) -> Optional[int]:
        """Extract the mamba slot index from block_ids_per_layer_groups, or None."""
        pt = self._registrar.self_extractor.page_table
        if pt is None:
            return None
        for lg_idx, lg in enumerate(pt.layer_groups):
            if lg.kind == CacheKind.STATE:
                block_ids = req_info.block_ids_per_layer_groups[lg_idx]
                if block_ids.size > 0:
                    return int(block_ids[0])
        return None

    def dispatch_task(self, task: KVRecvTask) -> None:
        params = task._params
        logger.debug(
            f"Receiver.dispatch_task: unique_rid={task._unique_rid}, ctx_dp_rank={params.ctx_dp_rank}"
        )
        receiver_req = self._build_recv_req_info(task)
        sender_dp_rank = params.ctx_dp_rank
        try:
            peer_infos: RankInfo = self._get_sender_info(params)
        except PeerIncompatibleError as e:
            # Fail only this request via the normal transfer-error path
            # (task ERROR -> session ERROR -> WaitResult.FAILED ->
            # DISAGG_TRANS_ERROR), so one incompatible context peer does not
            # take down the whole generation worker. The async path's
            # cross-rank consensus unions failed rids, so the request fails
            # globally once any rank fails here — ranks whose page table has
            # no recurrent layers (e.g. a hybrid-model PP stage) pass
            # validation and may still run a transfer that is then
            # discarded. The task is already in the session's _kv_tasks, no
            # bounce reservation exists yet, and session._sender_endpoints
            # is still empty, so the unpublished owner can close locally.
            logger.error(
                "dispatch_task: context peer incompatible, failing request "
                f"unique_rid={task._unique_rid}: {e}"
            )
            if self._enforce_physical_ownership:
                session = self._get_session(task._unique_rid)
                if session is None:
                    task.cancel_unpublished()
                else:
                    session.cancel_unpublished_task(task)
            task.fail(e)
            return

        if sender_dp_rank is not None:
            # Normal path: ctx_dp_rank is known, send to overlapping ranks.
            peer_overlap = self._registrar.get_peer_overlap(peer_infos, sender_dp_rank)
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

        # In gen-first ADP broadcast, peer_overlap contains the union of all DP
        # groups, but expected_transfers should reflect per-DP-group count since
        # only one DP group will actually process the context request.
        if sender_dp_rank is not None:
            task.expected_transfers = len(peer_overlap.ranks)
        else:
            task.expected_transfers = len(dp0_overlap.ranks)
        # TP fan-in splits ONE region equally, so allow it only for a uniform writer set:
        # _fanin_bounce_safe() (TP-by-head / even-PP), and never under ADP broadcast (sender_dp_rank
        # None), where the real writer count exceeds expected_transfers and would overflow the slot.
        topo_overlap = peer_overlap if sender_dp_rank is not None else dp0_overlap
        # Helix writers contribute unequal shares (one KV owner, one state
        # sender, the rest empty), so the fan-in equal split would overflow
        # into neighboring reservations; use the per-fragment path.
        cp_involved = self._registrar.self_rank_info.cp_size > 1 or peer_infos.cp_size > 1
        # Exact layout for a PP fan-in (uneven layer split, or groups with different slot
        # sizes): each writer gets its own exact sub-region instead of an equal share. With
        # TRTLLM_KV_BOUNCE_PP_UNEVEN_FANIN=1 for every fan-in it covers; unset, only where the
        # equal split is refused (a fan-in the equal split accepts keeps it); set otherwise, never.
        writer_block_bytes = None
        if (
            KV_BOUNCE_PP_UNEVEN_FANIN is not False
            and task.expected_transfers > 1
            and sender_dp_rank is not None
            and not cp_involved
            and topo_overlap.overlap_pp_size > 1
            and (
                KV_BOUNCE_PP_UNEVEN_FANIN
                or not self._fanin_bounce_safe(
                    topo_overlap,
                    peer_infos,
                    self._registrar.self_extractor.page_table,
                )
            )
            and self._fanin_bounce_safe(
                topo_overlap,
                peer_infos,
                self._registrar.self_extractor.page_table,
                allow_uneven_pp=True,
            )
        ):
            writer_block_bytes = self._pp_fanin_writer_block_bytes(
                topo_overlap, peer_infos, sender_dp_rank
            )
            if writer_block_bytes is not None and len(writer_block_bytes) != len(
                topo_overlap.ranks
            ):
                writer_block_bytes = None
        allow_bounce = task.expected_transfers == 1 or (
            sender_dp_rank is not None
            and not cp_involved
            and (
                writer_block_bytes is not None
                or self._fanin_bounce_safe(
                    topo_overlap,
                    peer_infos,
                    self._registrar.self_extractor.page_table,
                )
            )
        )
        # Recurrent (mamba/KDA) state rides the SAME coalesced write as the KV blocks,
        # so the bounce region must be sized for those bytes too.
        extra_bytes = 0
        mamba_dst_slot = self._get_mamba_slot(receiver_req)
        if mamba_dst_slot is not None:
            if peer_infos.page_table is None:
                allow_bounce = False  # cannot size the recurrent-state payload
            else:
                extra_bytes = mamba_receiver_payload_bytes(
                    sender_page_table=peer_infos.page_table,
                    receiver_page_table=self._registrar.self_extractor.page_table,
                    dst_slot=mamba_dst_slot,
                )
        # Recurrent-state bytes only (the drafter state below is not recurrent state): the
        # just-in-time grant keeps the rule of leaving recurrent state on the
        # dispatch-time reserve.
        recurrent_bytes = extra_bytes
        dflash_state = getattr(receiver_req, "dflash_state", None)  # (request stand-ins carry none)
        if dflash_state is not None:
            # The DFlash drafter-state slot rides the same coalesced write (last slice).
            extra_bytes += int(dflash_state[1])
        # Fan-in writers split layers only across PP stages; read the overlap only for a fan-in.
        reserve_kwargs = {}
        if writer_block_bytes is not None:
            reserve_kwargs["writer_block_bytes"] = writer_block_bytes
        writers_split_layers = task.expected_transfers > 1 and topo_overlap.overlap_pp_size > 1
        use_jit = allow_bounce and self._bounce_jit_eligible(
            sender_dp_rank, recurrent_bytes, task.expected_transfers, extra_bytes - recurrent_bytes
        )
        if use_jit:
            # No region is reserved here: each writer is granted its own slot on request. The cap
            # covers the drafter-state bytes the one writer appends to its last slice.
            bounced = self._bounce.register_jit(
                receiver_req,
                writer_ranks=tuple(peer_overlap.ranks),
                extra_bytes=extra_bytes,
                writers_split_layers=writers_split_layers,
                **reserve_kwargs,
            )
            if bounced:
                receiver_req.bounce_jit = True
        else:
            bounced = allow_bounce and self._bounce.reserve(
                receiver_req,
                task.expected_transfers,
                extra_bytes=extra_bytes,
                writers_split_layers=writers_split_layers,
                **reserve_kwargs,
            )
        session = self._get_session(task._unique_rid)
        if session is None:
            raise RuntimeError(
                f"dispatch_task: RxSession {task._unique_rid} not found; "
                "session may have been closed before dispatch"
            )
        sender_endpoints = {peer_infos.sender_endpoints[rank] for rank in peer_overlap.ranks}
        if (
            self._round_trip_on_dispatch is not None
            and sender_dp_rank is not None
            and not self._enforce_physical_ownership
        ):
            receiver_req.round_trip_return = self._round_trip_on_dispatch(
                task, receiver_req, peer_infos, list(peer_overlap.ranks)
            )
        # Fan-in: each sender gets its own sub-region base (writers must not overwrite); else serialize once.
        # A just-in-time request carries no base, so every writer gets the same message.
        fanin_bounce = bounced and task.expected_transfers > 1 and not use_jit
        key = (receiver_req.unique_rid, receiver_req.slice_id)
        receiver_req_bytes = None if fanin_bounce else receiver_req.to_bytes()
        if not self._enforce_physical_ownership:
            session.mark_transferring(task.slice_id)
            # Cache sender endpoints so cancel() can send CANCEL_SESSION to them.
            session._sender_endpoints.update(sender_endpoints)
            for i, rank in enumerate(peer_overlap.ranks):
                if task._perf_timer is not None:
                    task._perf_timer.record_task_start(rank)
                if fanin_bounce:
                    receiver_req.bounce_dst_base = self._bounce.writer_base(key, i)
                    if writer_block_bytes is not None:
                        receiver_req.bounce_dst_capacity = self._bounce.writer_capacity(key, i)
                    receiver_req_bytes = receiver_req.to_bytes()
                self._request_sender_data(peer_infos.sender_endpoints[rank], receiver_req_bytes)
            return

        peer_ranks = list(peer_overlap.ranks)
        serialized_requests: list[tuple[int, bytes]] = []
        for i, rank in enumerate(peer_ranks):
            if fanin_bounce:
                receiver_req.bounce_dst_base = self._bounce.writer_base(key, i)
                if writer_block_bytes is not None:
                    receiver_req.bounce_dst_capacity = self._bounce.writer_capacity(key, i)
                payload = receiver_req.to_bytes()
            else:
                assert receiver_req_bytes is not None
                payload = receiver_req_bytes
            serialized_requests.append((rank, payload))

        published_writers: set[int] = set()

        def publish_requests() -> None:
            for rank, payload in serialized_requests:
                if task._perf_timer is not None:
                    task._perf_timer.record_task_start(rank)
                published_writers.add(rank)
                try:
                    self._request_sender_data(peer_infos.sender_endpoints[rank], payload)
                except Exception:
                    published_writers.discard(rank)
                    raise

        # Gen-first ADP publishes the destination to every eligible DP group,
        # but the qualified immutable-request, no-retry/no-reroute profile
        # admits exactly one group. Track that group's distinct terminal
        # writers by count instead of sealing the full broadcast union.
        writer_cohort = (
            set(peer_ranks) if sender_dp_rank is not None or peer_infos.dp_size == 1 else None
        )
        if not session.try_begin_transfer(
            task.slice_id,
            sender_endpoints,
            writer_cohort,
            writer_candidates=set(peer_ranks),
            publish=publish_requests,
            published_writers=published_writers,
        ):
            self._bounce.release_idle_reservation(key)
            task.cancel_unpublished()
        return

    def _bounce_jit_eligible(
        self,
        sender_dp_rank: Optional[int],
        recurrent_bytes: int,
        expected_transfers: int = 1,
        drafter_bytes: int = 0,
    ) -> bool:
        """Whether a bounce-eligible request takes the just-in-time grant. An ineligible request
        under TRTLLM_KV_BOUNCE_JIT=1 keeps the dispatch-time reserve (logged once per reason).

        Note (DEP8): the DFlash drafter-state slot (TRTLLM_DFLASH_DISAGG_STATE) is
        appended by the one writer of a one-writer pairing to its last slice, so it rides a
        just-in-time grant like KV bytes: the writer's cap includes it. Recurrent (mamba/KDA)
        state stays on the dispatch-time reserve."""
        if not getattr(self, "_bounce_jit", False):
            return False
        reason = None
        if not getattr(self._bounce, "can_recv", False):
            reason = "no-recv-region"
        elif self._enforce_physical_ownership:
            reason = "physical-ownership"
        elif sender_dp_rank is None:
            reason = "adp-broadcast"
        elif recurrent_bytes:
            reason = "recurrent-state"
        elif drafter_bytes and expected_transfers != 1:
            reason = "drafter-state-fan-in"
        if reason is None:
            return True
        logger.warning_once(
            f"[kv-bounce] jit: not eligible ({reason}); using the dispatch-time reserve",
            key=f"kv-bounce-jit-ineligible-{reason}",
        )
        return False

    @staticmethod
    def _extract_info_endpoint(params: DisaggregatedParams) -> str:
        ep = params.ctx_info_endpoint
        if isinstance(ep, list):
            ep = ep[0] if ep else None
        if ep is None:
            raise ValueError("ctx_info_endpoint is required")
        return ep  # str (backward compat)

    def _should_register_peer(self, params: DisaggregatedParams) -> bool:
        endpoint = self._extract_info_endpoint(params)
        return endpoint not in self._sender_ep_instance_map

    def _get_or_connect_dealer(self, endpoint: Optional[str]):
        if endpoint is None:
            raise ValueError("Receiver: peer endpoint is None; peer may not have registered yet")
        if endpoint not in self._dealers:
            self._dealers[endpoint] = ZMQMessenger(mode="DEALER", endpoint=endpoint)
        return self._dealers[endpoint]

    def _get_sender_info(self, params: DisaggregatedParams) -> RankInfo:
        info_endpoint = self._extract_info_endpoint(params)
        if info_endpoint in self._incompatible_peers:
            # Known-incompatible peer: fail fast without another
            # REQUEST_INSTANCE_INFO round-trip or re-validation.
            raise PeerIncompatibleError(self._incompatible_peers[info_endpoint])
        if self._should_register_peer(params):
            logger.info(f"Registering peer in first request to endpoint '{info_endpoint}'")
            messenger = ZMQMessenger(mode="DEALER", endpoint=info_endpoint)
            try:
                messenger.send([MessageType.REQUEST_INSTANCE_INFO])
                message = messenger.receive()
                sender_info = RankInfo.from_bytes(message[0])
            finally:
                messenger.stop()

            # Recurrent-state (Mamba/KDA), replicated-role and draft-layer layout
            # gates on the receiver side. The sender-side check
            # (PeerRegistrar.register) runs in the sender's listener thread,
            # where exceptions are only logged, so reject here — before
            # REGISTER_RANK_INFO is even sent, so no dealers are connected and
            # no partial registration happens for the bad peer. The failure is
            # converted to PeerIncompatibleError (handled in dispatch_task) so
            # only requests targeting this peer fail, and cached so later
            # requests fail fast.
            try:
                MambaPolicy.validate_peer_compatible(
                    self._registrar.self_rank_info,
                    sender_info,
                    self._registrar.self_extractor.page_table,
                    sender_info.page_table,
                )
                AttentionPolicy.validate_peer_compatible(
                    self._registrar.self_extractor.page_table,
                    sender_info.page_table,
                )
                PeerRegistrar.validate_draft_layers(self._registrar.self_rank_info, sender_info)
                PeerRegistrar.validate_draft_context_window(
                    self._registrar.self_rank_info, sender_info
                )
            except ValueError as e:
                msg = (
                    f"context peer at '{info_endpoint}' is incompatible: {e} "
                    "(cached: all further requests to this context peer fail "
                    "fast; restart this generation worker to re-validate, "
                    "e.g. after redeploying a compatible server on the same "
                    "endpoint)"
                )
                self._incompatible_peers[info_endpoint] = msg
                raise PeerIncompatibleError(msg) from e

            for endpoint in sender_info.sender_endpoints:
                dealer = self._get_or_connect_dealer(endpoint)
                rank_info = self._registrar.self_rank_info
                dealer.send([MessageType.REGISTER_RANK_INFO, rank_info.to_bytes()])

            self._sender_ep_instance_map[info_endpoint] = sender_info
            return sender_info

        else:
            return self._sender_ep_instance_map[info_endpoint]

    def send_cancel_to_senders(self, unique_rid: int, sender_endpoints: set[str]) -> set[str]:
        """Notify senders and return the endpoints whose cancel message was sent."""
        message = [MessageType.CANCEL_SESSION, str(unique_rid).encode("ascii")]
        # Naming this rank asks for a fence: the ownership quiescence, or the direct-store fence.
        if self._enforce_physical_ownership or getattr(self, "_direct_store_export", False):
            rank_info = self._registrar.self_rank_info
            message.extend(
                [rank_info.instance_name.encode(), str(rank_info.instance_rank).encode("ascii")]
            )
        sent = set()
        for endpoint in sender_endpoints:
            try:
                self._get_or_connect_dealer(endpoint).send(message)
                sent.add(endpoint)
            except Exception as e:
                logger.warning(f"send_cancel_to_senders: failed for rid={unique_rid}: {e}")
        return sent

    def abandon_unpublished_receive(self, params: DisaggregatedParams, unique_rid: int) -> set[str]:
        """Tell the context peer that a receive which was never published is abandoned.

        A generation request that ends before its receive is published (the disagg coordinator holds publication until
        the admission readiness event completes, ``defer_unready_gen_receives``) owns no RxSession, so no sender
        endpoint was ever recorded and ``RxSession.cancel`` has nobody to notify; the context peer keeps its send
        session and its DFlash staging slot until the transfer timeout. This sends the same CANCEL_SESSION the started
        path sends, to the context ranks ``dispatch_task`` would have published to. It publishes nothing: the message
        carries only the request id, no destination address, so the peer cannot write into the pages this request held
        (the receive-ready ordering invariant holds by construction). Idempotent on the peer: a live session is
        cancelled once, an unknown id is parked as a pre-cancel.

        Best effort and non-blocking: only a context server this receiver already knows (``_sender_ep_instance_map``)
        is addressed, so no instance-info round trip runs on the executor thread. Returns the endpoints that were sent
        to (empty: peer unknown, ownership-enforced mode, or the send failed).
        """
        if self._enforce_physical_ownership:
            # that mode's cancel carries an acknowledgement handshake a never-published receive cannot complete
            return set()
        info_endpoint = self._extract_info_endpoint(params)
        peer_infos = self._sender_ep_instance_map.get(info_endpoint)
        if peer_infos is None:
            return set()
        sender_dp_rank = params.ctx_dp_rank
        if sender_dp_rank is not None:
            ranks = set(self._registrar.get_peer_overlap(peer_infos, sender_dp_rank).ranks)
        else:  # generation-first ADP: the request was broadcast to every DP group, so every group is told
            ranks = set()
            for dp in range(peer_infos.dp_size):
                ranks.update(self._registrar.get_peer_overlap(peer_infos, dp).ranks)
        return self.send_cancel_to_senders(
            unique_rid, {peer_infos.sender_endpoints[rank] for rank in ranks}
        )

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
                case MessageType.DIRECT_STORE_FENCED if self._direct_store_export:
                    try:
                        self._process_direct_store_fenced(msg)
                    except Exception as e:
                        logger.error(f"Receiver: error handling DIRECT_STORE_FENCED: {e}")
                case MessageType.DIRECT_STORE_POOLS_REQUEST if self._direct_store_export:
                    try:
                        self._handle_direct_store_pools(send_id, msg)
                    except Exception as e:
                        logger.error(f"Receiver: error handling DIRECT_STORE_POOLS_REQUEST: {e}")
                case MessageType.BOUNCE_GRANT_REQUEST if self._bounce_jit:
                    # Only a receiver that opted in (TRTLLM_KV_BOUNCE_JIT) answers grants;
                    # otherwise the request is an unknown message type, as without the knob.
                    try:
                        self._handle_bounce_grant(send_id, msg)
                    except Exception as e:
                        logger.error(f"Receiver: error handling BOUNCE_GRANT_REQUEST: {e}")
                case MessageType.PREFIX_DATA if self._prefix_pull_handler is not None:
                    try:
                        self._prefix_pull_handler(msg[1])
                    except Exception as e:
                        logger.error(f"Receiver: error handling PREFIX_DATA: {e}")
                case msg_type if self._round_trip_listener is not None and msg_type.startswith(
                    MessageType.KV_ROUND_TRIP_PREFIX
                ):
                    try:
                        self._round_trip_listener(
                            msg_type, msg[1] if len(msg) > 1 else b"", send_id
                        )
                    except Exception as e:
                        logger.error(f"Receiver: error handling {msg_type!r}: {e}")
                case _:
                    logger.error(f"Receiver received unknown message type: {msg[0]}")
            return True

        self._messenger.start_listener(handle_message)

    def _handle_direct_store_pools(self, send_id: bytes, message: list[bytes]) -> None:
        """Answer a writer's request for this worker's cache pool export (direct store) in-line on
        the ROUTER. A pool that cannot be exported answers an empty payload, so the writer keeps
        the existing path."""
        from .bounce.direct_store import export_pool_handles

        (nonce,) = _DIRECT_STORE_NONCE.unpack(message[1])
        if self._direct_store_payload is None:
            ri = self._registrar.self_rank_info
            ranges = [
                (int(ptr), int(size))
                for ptr, size, _dev, _name in get_unique_pool_memory_descs(
                    ri.page_table, ri.device_id
                )
            ]
            try:
                CUASSERT(cudart.cudaSetDevice(ri.device_id))
                self._direct_store_payload = export_pool_handles(ranges)
                logger.info(
                    f"[kv-bounce] direct store: exported {len(ranges)} cache pool range(s), "
                    f"{len(self._direct_store_payload)} bytes"
                )
            except (RuntimeError, ValueError) as e:
                logger.warning(f"[kv-bounce] direct store: cache pools not exported: {e}")
                self._direct_store_payload = b""
        self._messenger.send(
            [
                MessageType.DIRECT_STORE_POOLS,
                _DIRECT_STORE_NONCE.pack(nonce),
                self._direct_store_payload,
            ],
            recipient=send_id,
        )

    def _handle_bounce_grant(self, send_id: bytes, message: list[bytes]) -> None:
        """Answer a writer's just-in-time grant request in-line on the ROUTER (this runs on the
        listener thread that owns the socket). Never blocks; anything unexpected answers NO."""
        from .bounce.core import JitVerdict

        nonce = 0
        verdict, base, capacity = int(JitVerdict.NO), 0, 0
        try:
            peer_rank, unique_rid, receiver_slice_id, nbytes, nonce = _GRANT_REQ.unpack(message[1])
            session = self._get_session(unique_rid)
            if session is not None and 0 <= receiver_slice_id < len(session._kv_tasks):
                # the same key the result path uses for this writer's report
                key = (session.disagg_request_id, session._kv_tasks[receiver_slice_id].slice_id)
                verdict, base, capacity = self._bounce.grant(key, peer_rank, nbytes)
        except Exception as e:  # any fault answers NO: the writer then goes per-fragment
            logger.error(f"Receiver: bounce grant failed: {e}")
            verdict, base, capacity = int(JitVerdict.NO), 0, 0
        self._messenger.send(
            [MessageType.BOUNCE_GRANT, _GRANT_REPLY.pack(nonce, verdict, base, capacity)],
            recipient=send_id,
        )

    def _process_direct_store_fenced(self, message: list[bytes]) -> None:
        """Hand a sender's direct-store fence to the matching live request."""
        unique_rid, endpoint = int(message[1]), bytes(message[2]).decode()
        session = self._get_session(unique_rid)
        if session is not None:
            session.note_direct_store_fenced(endpoint)

    def _process_session_quiesced(self, message: list[bytes]) -> None:
        """Dispatch no-future-access proof only to the matching live request."""
        if not self._enforce_physical_ownership:
            return
        peer_rank, unique_rid = int(message[1]), int(message[2])
        session = self._get_session(unique_rid)
        if session is not None:
            session.process_session_quiesced(peer_rank)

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
            if self._enforce_physical_ownership:
                session.cancel_local(by_peer=True)
            else:
                session.cancel(by_peer=True)

    def _process_kv_agent_result(self, _send_id: bytes, message: list[bytes]):
        if message[0] != MessageType.KV_AGENT_RESULT:
            logger.error(
                f"_process_kv_agent_result: unexpected msg_type={message[0]!r}, expected KV_AGENT_RESULT"
            )
            return
        peer_rank, unique_rid, receiver_slice_id, is_last_slice, status_code, transfer_size = (
            _KV_RESULT_PREFIX.unpack(message[1])
        )
        from .bounce import decode_result_tail

        dst_ptrs, sizes, src_base = decode_result_tail(message)
        session = self._get_session(unique_rid)
        if session is None:
            logger.warning(
                f"_process_kv_agent_result: session {unique_rid} not found (already closed?), dropping status"
            )
            return
        session.process_kv_agent_result(
            peer_rank,
            receiver_slice_id,
            is_last_slice,
            _AGENT_RESULT_BY_CODE[status_code],
            dst_ptrs=dst_ptrs,
            sizes=sizes,
            src_base=src_base,
            transfer_size=transfer_size,
        )

    def _process_aux_agent_result(self, _send_id: bytes, message: list[bytes]):
        _msg_type, peer_rank, unique_rid, status = decode_message(message)
        peer_rank = int(peer_rank)
        unique_rid = int(unique_rid)
        session = self._get_session(unique_rid)
        if session is None:
            logger.warning(
                f"_process_aux_agent_result: session {unique_rid} not found (already closed?), dropping status"
            )
            return
        session.process_aux_agent_result(peer_rank, AgentResult(status))

    def _request_sender_data(self, endpoint: str, receiver_info_bytes: bytes):
        # receiver_info serialized once and reused for every peer rank (block-table msgpack isn't free at fan-out).
        logger.debug("Sending data request to endpoint '%s'", endpoint)
        messenger = self._get_or_connect_dealer(endpoint)
        messenger.send([MessageType.REQUEST_DATA, receiver_info_bytes])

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
    ):
        super().__init__(receiver, SessionArgsBase(params, prompt_len=prompt_len))
        self._timeout_s = timeout_s
        self._need_aux = params.schedule_style == DisaggScheduleStyle.GENERATION_FIRST
        self._enforce_physical_ownership = getattr(receiver, "_enforce_physical_ownership", False)
        self._receiver: Receiver  # narrow base class type for Pylance
        self.request_id = request_id
        self._retirement = None
        if retirement_watchdog is not None:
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
        self.transfer_start_time = None
        self.transfer_end_time = None
        self.kv_cache_size_bytes: int = 0
        self._kv_tasks: list[KVRecvTask] = []
        self._aux_count = 0
        self._aux_status: TaskStatus = TaskStatus.INIT
        self._publication_may_have_escaped = False
        self._aux_physical_owner: Optional[_ReceiveOperationOwner] = None
        if self._enforce_physical_ownership and self._need_aux:
            self._aux_physical_owner = _ReceiveOperationOwner(self._retirement)
            self._aux_physical_owner.begin_publication()
        self._sender_endpoints: set[str] = set()
        self._cancelled_sender_endpoints: set[str] = set()
        self._cancel_notification_started = False
        # Direct store (TRTLLM_KV_BOUNCE_DIRECT_STORE): senders may store into this request's pages
        # with no receive stage of ours in between, so a failed or cancelled receive keeps its pages
        # until every published writer has reported or every sender has fenced the request.
        self._direct_store = not self._enforce_physical_ownership and bool(
            getattr(receiver, "_direct_store_export", False)
        )
        self._ds_lock = threading.Lock()
        self._ds_published_slices: set[int] = set()
        self._ds_fence_asked: set[str] = set()
        self._ds_fenced: set[str] = set()
        self._ds_fence_deadline: Optional[float] = None
        self._ds_deadline_logged = False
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
        params = self._base_args.params
        if params.disagg_request_id is not None:
            return params.disagg_request_id
        # ctx_request_id is set on gen-side requests to the ctx server's request ID,
        # which matches the key the ctx TxSession registered under.  Fall back to
        # the local request_id only when neither field is available.
        if params.ctx_request_id is not None:
            return params.ctx_request_id
        return self.request_id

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
                    self._receiver._bounce.abort_publication(
                        (self.disagg_request_id, task.slice_id),
                        published_writers,
                    )
                    task.abort_publication(published_writers)
                    if self._aux_physical_owner is not None:
                        self._aux_physical_owner.abort_publication(published_writers)
                    raise
            task.finish_publication()
            if self._aux_physical_owner is not None:
                self._aux_physical_owner.finish_publication()
            return True

    def mark_transferring(self, slice_id: int, writer_cohort: Optional[set[int]] = None) -> None:
        if not self._enforce_physical_ownership:
            with self.lock:
                self._kv_tasks[slice_id].status = TaskStatus.TRANSFERRING
            if getattr(self, "_direct_store", False):
                with self._ds_lock:
                    self._ds_published_slices.add(slice_id)
            return
        if writer_cohort is None:
            raise ValueError("ownership-mode publication requires an explicit writer cohort")
        if not self.try_begin_transfer(slice_id, set(), writer_cohort):
            raise RuntimeError(
                f"RxSession {self.disagg_request_id} became terminal before publication"
            )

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
            if self.cancel_unpublished_task(task):
                self._receiver._bounce.release_idle_reservation(
                    (self.disagg_request_id, task.slice_id)
                )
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
        dst_ptrs=None,
        sizes=None,
        src_base=None,
        transfer_size: int = 0,
    ):
        with self._ownership_evidence_guard(), self.lock:
            if self._retirement is not None and self._closed:
                return
            assert receiver_slice_id < len(self._kv_tasks), (
                f"Receiver got receiver_slice_id={receiver_slice_id} but only has "
                f"{len(self._kv_tasks)} receive task(s) for request {self.request_id}. "
                f"The sender echoes this index back from RecvReqInfo, so it must "
                f"address a task this receiver posted."
            )
            task = self._kv_tasks[receiver_slice_id]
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
            if status == AgentResult.FAILED_QUIESCED:
                if not self._enforce_physical_ownership:
                    raise RuntimeError("received physical settlement without ownership enabled")
                try:
                    accepted = task.record_writer_settlement(peer_rank)
                except Exception as error:
                    self._record_ownership_evidence_error(error)
                    raise
                if accepted:
                    self._receiver._bounce.record_failure(
                        (self.disagg_request_id, task.slice_id), peer_rank
                    )
                return
            if self._enforce_physical_ownership:
                if status == AgentResult.FAILED or is_last_slice:
                    try:
                        accepted, all_succeeded = task.record_writer_result(
                            peer_rank,
                            status == AgentResult.SUCCESS,
                            wait_for_local_completion=(status == AgentResult.SUCCESS),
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

                from .bounce import scatter_write_result

                on_done = None
                if is_last_slice and all_succeeded:
                    # Completing message: defer task.complete()+perf until the scatter has actually
                    # landed. scatter_write_result fires this inline for the non-bounced path, or on
                    # the scatter worker (after cudaStreamSynchronize) for the bounced path, so the
                    # gen consumer never observes completion before the KV is scattered into place.
                    request_id = self.request_id
                    ri = self._receiver._registrar.self_rank_info
                    instance_name, instance_rank = ri.instance_name, ri.instance_rank

                    def on_done(
                        success,
                        task=task,
                        peer_rank=peer_rank,
                        receiver_slice_id=receiver_slice_id,
                        request_id=request_id,
                        instance_name=instance_name,
                        instance_rank=instance_rank,
                    ):
                        # Runs on the scatter worker thread for the bounced path. Do not acquire
                        # RxSession.lock here: the non-bounced path invokes this callback inline
                        # while already holding it. Task outcome/ownership locks are independent.
                        # complete() sets status before _event for wait_complete's status-first poll.
                        if self._enforce_physical_ownership:
                            task.finish_local_completion()
                        if not success:
                            task.fail(
                                RuntimeError(
                                    f"KV bounce scatter failed for request {request_id} "
                                    f"slice={receiver_slice_id}"
                                )
                            )
                            return
                        if task.status == TaskStatus.ERROR:
                            return  # a concurrent FAILED writer already failed it; don't un-fail
                        task.complete()
                        # Record completion before best-effort diagnostics can block the worker.
                        if all(t.status == TaskStatus.TRANSFERRED for t in self._kv_tasks):
                            self.transfer_end_time = tensorrt_llm.bindings.global_steady_clock_now()
                        try:
                            if task._perf_timer is not None:
                                task._perf_timer.record_task_end(peer_rank)
                            task.print_perf_info(peer_rank, instance_name, instance_rank)
                        except Exception as e:  # perf is best-effort; never block completion
                            logger.warning(
                                f"KV transfer perf logging failed for request {request_id} "
                                f"slice={receiver_slice_id}: {e}"
                            )
                        logger.debug(
                            f"KV transfer complete for request {request_id} "
                            f"slice={receiver_slice_id}"
                        )

                scatter_write_result(
                    self._receiver._bounce,
                    (self.disagg_request_id, task.slice_id),
                    peer_rank,
                    dst_ptrs,
                    sizes,
                    src_base,
                    on_done,
                )
            elif status == AgentResult.FAILED:
                detail = (
                    f"KV transfer failed for request {self.request_id} "
                    f"slice={receiver_slice_id} "
                    f"peer_rank={peer_rank} is_last_slice={is_last_slice} "
                    f"(reported by remote agent; see sender-side log for nixl_status)"
                )
                logger.error(detail)
                # Drain-before-release: record this writer FAILED; the owner frees the shared region
                # only once every fan-in writer is terminal (freeing now could race a sibling's RMA).
                self._receiver._bounce.record_failure(
                    (self.disagg_request_id, task.slice_id), peer_rank
                )
                task.fail(RuntimeError(detail))
                if self._terminal_status is None:  # Don't overwrite CANCELLED with ERROR
                    self._terminal_status = SessionStatus.ERROR

    def process_aux_agent_result(self, peer_rank: int, status: AgentResult):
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
                        peer_rank,
                        status == AgentResult.SUCCESS,
                        wait_for_local_completion=False,
                    )
                except Exception as error:
                    self._aux_status = TaskStatus.ERROR
                    self._record_ownership_evidence_error(error)
                    raise
                if not accepted:
                    return
            if status == AgentResult.SUCCESS:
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

    def has_failed(self) -> bool:
        """Non-blocking check: has the transfer failed or been cancelled?"""
        return self.status in (SessionStatus.ERROR, SessionStatus.CANCELLED)

    def resources_drained(self) -> bool:
        if not self._enforce_physical_ownership:
            return (
                not any(task.status == TaskStatus.TRANSFERRING for task in self._kv_tasks)
                and not self.direct_store_release_pending()
            )
        retirement = getattr(self, "_retirement", None)
        if retirement is not None and not retirement.can_retire():
            return False
        kv_drained = all(task.resources_drained for task in self._kv_tasks)
        aux_drained = self._aux_physical_owner is None or self._aux_physical_owner.resources_drained
        return kv_drained and aux_drained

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
                rid_slice = (self.disagg_request_id, task.slice_id)
                if task.status == TaskStatus.INIT:
                    if self._enforce_physical_ownership:
                        task.cancel_unpublished()
                    self._receiver._bounce.release_idle_reservation(rid_slice)
                    task.fail(exc)
                else:
                    has_active_access = (
                        not task.resources_drained
                        if self._enforce_physical_ownership
                        else task.status == TaskStatus.TRANSFERRING
                    )
                    if has_active_access:
                        self._receiver._bounce.orphan_reservation(rid_slice)
            if self._aux_physical_owner is not None and not self._publication_may_have_escaped:
                self._aux_physical_owner.cancel_unpublished()
            return True

    def capture_cancel_targets(self) -> set[str]:
        with self.lock:
            return set(self._sender_endpoints)

    def notify_cancel(self, sender_endpoints: Optional[set[str]] = None) -> None:
        with self._publication_lock:
            if sender_endpoints is None:
                sender_endpoints = self.capture_cancel_targets()
            if self._enforce_physical_ownership:
                with self.lock:
                    self._cancel_notification_started = True
                sender_endpoints = sender_endpoints - self._cancelled_sender_endpoints
            if getattr(self, "_direct_store", False):
                # Ask each sender once; the cancellation carries the request for its fence.
                with self._ds_lock:
                    sender_endpoints = set(sender_endpoints) - self._ds_fence_asked
                if not sender_endpoints:
                    return
            sent = self._receiver.send_cancel_to_senders(self.disagg_request_id, sender_endpoints)
            if self._enforce_physical_ownership and sent:
                self._cancelled_sender_endpoints.update(sent)
            if getattr(self, "_direct_store", False) and sent:
                with self._ds_lock:
                    self._ds_fence_asked.update(sent)
                    if self._ds_fence_deadline is None:
                        self._ds_fence_deadline = time.monotonic() + _DIRECT_STORE_FENCE_TIMEOUT_S

    def note_direct_store_fenced(self, endpoint: str) -> None:
        """Record a sender's fence: none of its stores into this request can still run or start."""
        if getattr(self, "_direct_store", False):
            with self._ds_lock:
                self._ds_fenced.add(endpoint)

    def direct_store_release_pending(self) -> bool:
        """Whether a failed or cancelled receive must still keep its destination pages.

        Only with direct store, where a sender stores into the pages with no receive stage of ours
        in between. A sender reports a store only after its copy has finished, so a published piece
        whose writers have all reported is no longer being written. Otherwise the pages stay until
        every sender this request was published to has fenced it (or the fence deadline passes).
        A receive that has not failed is never held here: it completes only once every writer has
        reported.
        """
        if not getattr(self, "_direct_store", False) or not self.has_failed():
            return False
        with self._ds_lock:
            published = set(self._ds_published_slices)
            fenced = set(self._ds_fenced)
            deadline = self._ds_fence_deadline
        if not any(self._kv_tasks[i].reports_outstanding for i in published):
            return False
        targets = set(self._sender_endpoints)
        if targets and targets <= fenced:
            return False
        if deadline is not None and time.monotonic() >= deadline:
            if not self._ds_deadline_logged:
                self._ds_deadline_logged = True
                logger.error(
                    f"[kv-bounce] direct store: RxSession {self.disagg_request_id} releases its "
                    f"pages without a fence from {sorted(targets - fenced)} after "
                    f"{_DIRECT_STORE_FENCE_TIMEOUT_S:.0f}s"
                )
            return False
        return True

    def process_session_quiesced(self, peer_rank: int) -> None:
        """Settle missing pieces only after every published candidate fences writes."""
        with self._ownership_evidence_guard(), self.lock:
            if (
                not self._enforce_physical_ownership
                or self._closed
                or not self._cancel_notification_started
                or not self.has_failed()
            ):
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
        return not self.resources_drained()

    def _failed_wait_result(self) -> Optional[WaitResult]:
        return (
            WaitResult.FAILED
            if not self._enforce_physical_ownership or self.resources_drained()
            else None
        )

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
                done = task.wait(timeout=timeout)
                if not done:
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
                if retirement is not None and retirement.controller.admission_closed:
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
            if getattr(self, "_closed", False):
                return True
            self._closed = True
        if self._aux_buffer is not None and self.aux_slot is not None:
            self._aux_buffer.free_slot(self.aux_slot)
            self.aux_slot = None
        st = _dflash_state()
        if st is not None:
            # A completed receive filed its slot for the install already (received()); this
            # frees one a failed or cancelled receive still holds.
            st.receive_failed(self.disagg_request_id)
        # Unregister from Receiver; keep fields alive for in-flight listener messages.
        if self._receiver is not None:
            # Reclaim any bounce region still live at teardown (closed mid-transfer) so it isn't
            # leaked; a no-op for finished or non-bounce transfers.
            for task in self._kv_tasks:
                self._receiver._bounce.orphan_reservation((self.disagg_request_id, task.slice_id))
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
    def __init__(self, rank_info: RankInfo, addr: Optional[str] = None, port: Optional[int] = None):
        self._rank_info = rank_info
        self._shutdown = False  # must be set before _start_listener() so __del__ is safe
        if addr is None and port is None:
            endpoint = f"tcp://{get_local_ip()}:*"
        else:
            endpoint = f"tcp://{addr}:{port}"
        self._messenger = ZMQMessenger(mode="ROUTER", endpoint=endpoint)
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

    def _handle_rank_info_request(self, send_id: bytes, _message: list[bytes]):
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


def _create_nixl_agent(
    name: str,
    rank: int,
    world_size: int,
    agent_buffer_size_mb: int = 0,
    agent_bounce_params: Optional[Dict[str, str]] = None,
) -> NixlTransferAgent:
    num_threads = int(os.environ.get("TRTLLM_NIXL_NUM_THREADS", "8"))
    kwargs = {}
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
        **kwargs,
    )


def _make_aux_buffer(
    kvm: KVCacheManager, max_slots: int, max_draft_len: Optional[int] = None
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
    kv_cache_manager: KVCacheManager
    device_id: int
    instance_name: str
    max_concurrent_sessions: int = 0
    max_draft_len: Optional[int] = None
    tx_timeout_s: Optional[float] = None
    rx_timeout_s: Optional[float] = None
    bounce: Optional["Config"] = None
    tx_overall_timeout_s: Optional[float] = None
    enforce_physical_ownership: bool = False
    # Internal activation gate: only the qualified containment policy supplies it.
    quiescence_fatal_callback: Optional[Callable[[QuiescenceFatalEvent], None]] = None
    # Transfer-agent staging (bounce v2) buffer size in MiB; 0 disables the
    # fast path. Derived upstream from CacheTransceiverConfig: it equals
    # kv_cache_bounce_size_mb when agent_bounce_buffer_enable is set (in which
    # case `bounce` above is off) and 0 otherwise.
    agent_buffer_size_mb: int = 0
    # Expert bounce knobs (TRTLLM_NIXL_BOUNCE_* names without the prefix and the
    # trailing _BYTES, lowercased); dict > env > default. Ignored when
    # agent_buffer_size_mb == 0.
    agent_bounce_params: Optional[Dict[str, str]] = None


class TransferWorker:
    def __init__(self, config: TransferWorkerConfig):
        self._config = config
        self._retirement_watchdog = None
        if config.quiescence_fatal_callback is not None:
            if not config.enforce_physical_ownership:
                raise ValueError("deadline retirement requires physical ownership")
            for timeout in (config.tx_overall_timeout_s, config.rx_timeout_s):
                if timeout is None or not math.isfinite(timeout) or timeout <= 0:
                    raise ValueError(
                        "deadline retirement requires finite positive transfer timeouts"
                    )
            self._retirement_watchdog = RetirementWatchdog(self._on_quiescence_fatal)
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
        self._setup_peer_infrastructure(kvm)
        self._setup_transfer_engine()
        if self._retirement_watchdog is not None:
            self._retirement_watchdog.start()

    def _on_quiescence_fatal(self, event: QuiescenceFatalEvent) -> None:
        """Forward fatal evidence while rooting all worker-owned resources.

        Args:
            event: Immutable deadline decision; never authorizes resource release.
        """
        callback = self._config.quiescence_fatal_callback
        assert callback is not None
        callback(event)

    def request_shutdown(self) -> None:
        """Close admission and start drain before any potentially blocking teardown."""
        watchdog = getattr(self, "_retirement_watchdog", None)
        if watchdog is not None:
            watchdog.request_shutdown()

    def populate_instance_and_rank_info(self, endpoints: list[str], layer_num_per_pp: list[int]):
        assert self._rank_info is not None
        self._rank_info.sender_endpoints = endpoints
        self._rank_info.layer_num_per_pp = layer_num_per_pp

    def create_tx_session(self, request: LlmRequest, prompt_len: Optional[int] = None) -> TxSession:
        """``prompt_len`` overrides the request's prompt length as the span the session sends
        (a prefix export sends a block-aligned prefix of the request's tokens)."""
        params = request.py_disaggregated_params
        assert params is not None
        return TxSession(
            request_id=request.py_request_id,
            params=params,
            sender=self._sender,
            aux_buffer=self._aux_buffer,
            timeout_s=self._config.tx_timeout_s,
            prompt_len=request.prompt_len if prompt_len is None else prompt_len,
            overall_timeout_s=self._config.tx_overall_timeout_s,
            retirement_watchdog=getattr(self, "_retirement_watchdog", None),
        )

    # -- cross-instance prefix pull (TLLM_KV_PREFIX_PULL) --------------------------------------

    def set_prefix_pull_handlers(
        self,
        on_pull: Optional[Callable[[bytes], None]],
        on_data: Optional[Callable[[bytes], None]],
    ) -> None:
        """Route PREFIX_PULL (Sender listener) and PREFIX_DATA (Receiver listener) payloads."""
        self._sender._prefix_pull_handler = on_pull
        self._receiver._prefix_pull_handler = on_data

    @property
    def receiver_endpoint(self) -> str:
        return self._receiver.endpoint

    def resolve_peer_sender_endpoints(self, params: DisaggregatedParams) -> list[str]:
        """Every sender endpoint of the instance behind ``params.ctx_info_endpoint``.

        Executor thread only (same discipline as the receive path, which makes the same call):
        the first call per peer fetches its rank info and registers this rank with its senders.
        """
        return list(self._receiver._get_sender_info(params).sender_endpoints)

    def send_control_message(self, endpoint: str, frames: list[bytes]) -> None:
        """Send one control message on the executor thread's DEALER to ``endpoint``."""
        self._receiver._get_or_connect_dealer(endpoint).send(frames)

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
        )

    def abandon_unpublished_receive(self, params: DisaggregatedParams, unique_rid: int) -> set[str]:
        """Tell the context peer of a receive that was never published that it is abandoned."""
        return self._receiver.abandon_unpublished_receive(params, unique_rid)

    def has_all_peer_req_infos_for_send(self, unique_rid: int) -> bool:
        return self._sender.has_all_peer_req_infos(unique_rid)

    def sweep_stale_req_infos(self):
        """Forward to Sender to evict orphaned RecvReqInfo from ADP broadcast."""
        self._sender.sweep_stale_req_infos()

    def _setup_peer_infrastructure(self, kvm: KVCacheManager):
        self._rank_info_server = RankInfoServer(self._rank_info) if kvm.mapping.rank == 0 else None
        self._kv_extractor = KVRegionExtractorV1(kvm)
        self._peer_registrar = PeerRegistrar(self._rank_info, self._kv_extractor)

    def _setup_transfer_engine(self):
        torch.cuda.set_device(self._config.device_id)
        CUASSERT(cudart.cudaSetDevice(self._config.device_id))
        mapping = self._config.kv_cache_manager.mapping
        self._agent = _create_nixl_agent(
            self._rank_info.instance_name + str(self._rank_info.instance_rank),
            rank=mapping.rank,
            world_size=mapping.world_size,
            agent_buffer_size_mb=self._config.agent_buffer_size_mb,
            agent_bounce_params=self._config.agent_bounce_params,
        )
        # The pure-Python agent has no bounce_enabled attribute and already warns on its own.
        if (
            self._config.agent_buffer_size_mb > 0
            and hasattr(self._agent, "bounce_enabled")
            and not self._agent.bounce_enabled
        ):
            logger.warning(
                f"TransferWorker: the C++ transfer-agent bounce was requested "
                f"(agent_bounce_buffer_enable=True, kv_cache_bounce_size_mb="
                f"{self._config.agent_buffer_size_mb}) but is inactive on agent "
                f"{self._agent.name} (init failed); standard per-descriptor NIXL "
                "transfers are in use."
            )
        self._registered_mem: list = []
        try:
            self._register_kv_cache()
            if self._aux_buffer is not None:
                self._register_aux_buffer()
            self._attach_dflash_state()
            from .bounce import create_bounce

            self._bounce = create_bounce(
                self._agent,
                self._config.bounce,
                device_id=self._config.device_id,
                page_table=self._rank_info.page_table,
            )
            # The bounce object owns its own NIXL descriptors (deregistered by Transport.close in
            # shutdown), so they are NOT added to _registered_mem — single-source to avoid a
            # double deregister.
            self._sender = Sender(
                self._peer_registrar,
                self._agent,
                bounce=self._bounce,
                enforce_physical_ownership=self._config.enforce_physical_ownership,
                retirement_watchdog=self._retirement_watchdog,
            )
            self._receiver = Receiver(
                self._peer_registrar,
                self._agent,
                bounce=self._bounce,
                enforce_physical_ownership=self._config.enforce_physical_ownership,
                retirement_watchdog=self._retirement_watchdog,
            )
            self._rank_info.transfer_engine_info = bytes(self._agent.get_local_agent_desc())
            self._rank_info.self_endpoint = self._receiver.endpoint
        except Exception:
            # shutdown()'s getattr guards handle whichever attrs got set before the failure.
            try:
                self.shutdown()
            except Exception as e:
                logger.warning(f"TransferWorker init-failure cleanup: {e}")
            raise

    def _register_kv_cache(self):
        assert self._rank_info.page_table is not None
        memory_descs = get_unique_pool_memory_descs(
            self._rank_info.page_table, self._rank_info.device_id
        )
        if memory_descs:
            reg_memory_desc = RegMemoryDescs("VRAM", memory_descs)
            self._agent.register_memory(reg_memory_desc)
            logger.debug(f"Registered KV cache memory with transfer agent: {memory_descs}")
            self._registered_mem.append(reg_memory_desc)

    def _attach_dflash_state(self):
        """Register the DFlash drafter-state staging pool (TRTLLM_DFLASH_DISAGG_STATE=1).

        The pool is allocated with the drafter arena (warmup, after this worker exists), so the
        registration usually happens later; it then refreshes this rank's exported agent
        descriptor, which peers load when they first register with it (after warmup).
        """
        st = _dflash_state()
        if st is None:
            return
        device_id = self._config.device_id

        def register(ptr: int, nbytes: int) -> None:
            desc = RegMemoryDescs("VRAM", [(ptr, nbytes, device_id, "dflash_disagg_state")])
            self._agent.register_memory(desc)
            self._registered_mem.append(desc)
            if self._rank_info.transfer_engine_info:
                self._rank_info.transfer_engine_info = bytes(self._agent.get_local_agent_desc())
            logger.info(
                f"DFlash disagg state: registered {nbytes} B staging pool with the transfer agent"
            )

        st.attach(register)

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

    def round_trip_attach(self, ctx_listener, gen_listener, on_dispatch) -> None:
        """KV round trip (TRTLLM_KV_ROUND_TRIP=1): route KV_ROUND_TRIP_* messages to the KV round trip runtime and let
        it track receives."""
        self._sender._round_trip_listener = ctx_listener
        self._receiver._round_trip_listener = gen_listener
        self._receiver._round_trip_on_dispatch = on_dispatch

    def round_trip_advertise(self, return_path: Optional[str]) -> None:
        """KV round trip (TRTLLM_KV_ROUND_TRIP=1): name the return path this worker releases chains for in the rank
        information it serves (None: it releases none), before it serves any; a generation worker tracks
        a receive only from a context instance that names its own return path."""
        assert self._rank_info is not None
        self._rank_info.round_trip_return = return_path

    def round_trip_peer_snapshot(self, unique_rid: int):
        return self._sender.round_trip_peer_snapshot(unique_rid)

    @property
    def round_trip_sender(self):
        """KV round trip: the sender, whose registrar and direct-store imports the return path reads."""
        return self._sender

    @property
    def page_table(self):
        assert self._rank_info is not None
        return self._rank_info.page_table

    def shutdown(self):
        if getattr(self, "_shutdown", False):
            return
        self.request_shutdown()
        st = _dflash_state()
        if st is not None:
            # This agent's registration of the staging pool goes with it; a later worker
            # (the final executor after KV estimation) attaches and registers again.
            st.detach()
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
        receiver = getattr(self, "_receiver", None)
        if receiver is not None:
            receiver.shutdown()
        if rank_info_server is not None:
            rank_info_server.shutdown()
        self._shutdown = True
        # Close the bounce transport (stops its scatter thread, deregisters its own descriptors and
        # frees the VMM buffers) once the receiver listener is stopped so no new scatter is enqueued.
        # No-op for the non-bounced path (NoBounceTransport.close); without this the daemon thread + fabric
        # buffers leak until process exit.
        bounce = getattr(self, "_bounce", None)
        if bounce is not None:
            try:
                bounce.close()
            except Exception as e:
                logger.warning(f"TransferWorker.shutdown: bounce close failed: {e}")
        # Deregister NIXL memory before agent.shutdown so pinned GPU memory is released
        # (e.g. when the KV cache manager is recreated after profiling).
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
            logger.warning(f"TransferWorker.__del__: exception during shutdown: {e}")

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb):
        self.shutdown()

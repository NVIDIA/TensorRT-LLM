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

import os
import queue
import struct
import threading
import time
import weakref
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, List, Optional, Union

import msgpack
import numpy as np
import torch

try:
    from cuda.bindings import runtime as cudart
except ImportError:
    from cuda import cudart

import tensorrt_llm.bindings
from tensorrt_llm import logger
from tensorrt_llm._torch.disaggregation.base.agent import (
    BaseTransferAgent,
    MemoryDescs,
    MemoryType,
    RegMemoryDescs,
    TransferOp,
    TransferRequest,
)
from tensorrt_llm._torch.disaggregation.base.region import IndexRange, KVRegionSpec
from tensorrt_llm._torch.disaggregation.base.transfer import (
    KVSlice,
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
from tensorrt_llm._torch.disaggregation.native.mixers.ssm.peer import MambaPolicy
from tensorrt_llm._torch.disaggregation.native.peer import PeerOverlap, PeerRegistrar
from tensorrt_llm._torch.disaggregation.native.perf_logger import PerfTimer, perf_log_manager
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
from tensorrt_llm._torch.disaggregation.native.utils import get_local_ip
from tensorrt_llm._torch.disaggregation.nixl.agent import NixlTransferAgent
from tensorrt_llm._torch.disaggregation.resource.kv_extractor import KVRegionExtractorV1
from tensorrt_llm._torch.disaggregation.resource.page import KVCachePageTable, MapperKind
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

# Keep standalone TxSession waits responsive to cancellation even when callers
# do not configure a sender-future wait slice.
_FALLBACK_TX_WAIT_SLICE_S = 1.0
# Keep direct/standalone TxSession block-all waits finite when the caller omits
# an overall deadline. KvCacheTransceiverV2 requires a configured transfer
# timeout before it creates either sender or receiver sessions.
_FALLBACK_TX_OVERALL_TIMEOUT_S = 60.0


class _AgentOperationGate:
    """Reader/writer gate for NIXL transfers and remote-metadata updates."""

    def __init__(self):
        self._condition = threading.Condition()
        self._active_transfers = 0
        self._metadata_active = False
        self._metadata_waiters = 0

    @contextmanager
    def transfer(self):
        with self._condition:
            # Prefer a waiting metadata update so a continuous transfer stream
            # cannot starve first-use peer registration.
            while self._metadata_active or self._metadata_waiters > 0:
                self._condition.wait()
            self._active_transfers += 1
        try:
            yield
        finally:
            with self._condition:
                self._active_transfers -= 1
                if self._active_transfers == 0:
                    self._condition.notify_all()

    @contextmanager
    def metadata(self):
        with self._condition:
            self._metadata_waiters += 1
            try:
                while self._metadata_active or self._active_transfers > 0:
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
    block_ids_per_layer_groups: list[
        np.ndarray
    ]  # Block IDs per layer group, each np.ndarray(dtype=np.int64)
    unique_rid: int
    # Block-aligned token offset where the receiver's block list starts.
    # None means "end-of-range suffix" — sender derives it from len(blocks).
    dst_start_token: Optional[int] = None
    aux_slot: Optional[int] = None
    mamba_state_index: Optional[int] = None
    slice_id: Optional[int] = None
    need_aux: bool = False
    bounce_dst_base: Optional[int] = None
    # Set when the receiver bounces only these of its layer groups: the senders gather those
    # fragments into their share of the region (bounce_writer_bytes each) and write the rest in
    # place. Sent only when set, so peers that predate them still parse the request.
    bounce_layer_groups: Optional[List[int]] = None
    bounce_writer_bytes: Optional[int] = None

    def to_bytes(self) -> bytes:
        partial_bounce = (
            {}
            if self.bounce_layer_groups is None
            else {
                "bounce_layer_groups": [int(g) for g in self.bounce_layer_groups],
                "bounce_writer_bytes": self.bounce_writer_bytes,
            }
        )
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
                "mamba_state_index": self.mamba_state_index,
                "slice_id": self.slice_id,
                "need_aux": self.need_aux,
                "bounce_dst_base": self.bounce_dst_base,
                **partial_bounce,
            }
        )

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
    is_last_slice: bool = False
    meta_type: WriteMetaType = WriteMetaType.KV
    bounce_dst_base: Optional[int] = None
    # Partial bounce: the leading bounce_num_frags fragments are gathered into this writer's
    # bounce_writer_bytes share of the region; the rest are written in place. None: all of them.
    bounce_num_frags: Optional[int] = None
    bounce_writer_bytes: Optional[int] = None
    # Set by Sender._enqueue while the work item owns the Tx session's
    # queued-or-active lifetime reservation. Worker completion releases it.
    owner_session: Optional["TxSession"] = None


class MessageType:
    TERMINATION = b"TERMINATION"
    KV_AGENT_RESULT = b"KV_AGENT_RESULT"
    REQUEST_DATA = b"REQUEST_DATA"
    REQUEST_INSTANCE_INFO = b"REQUEST_INSTANCE_INFO"
    REGISTER_RANK_INFO = b"REGISTER_RANK_INFO"
    AUX_AGENT_RESULT = b"AUX_AGENT_RESULT"
    CANCEL_SESSION = b"CANCEL_SESSION"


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


class AgentResult(Enum):
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"


# KV_AGENT_RESULT prefix in one struct frame (was ascii frames serialized/parsed under the
# GIL per slice per writer): instance_rank, unique_rid, slice_id, is_last, status,
# transfer_size. The optional bounce tail follows at message[2:].
_KV_RESULT_PREFIX = struct.Struct("<qqq?Bq")
_AGENT_RESULT_CODE = {AgentResult.SUCCESS: 0, AgentResult.FAILED: 1}
_AGENT_RESULT_BY_CODE = {0: AgentResult.SUCCESS, 1: AgentResult.FAILED}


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


@dataclass
class _QueuedMessage:
    endpoint: str
    message: list[bytes]
    initial_attempt: bool = True


class _ReliableMessageOutbox:
    """Single-threaded, at-least-once delivery for terminal control messages.

    All ZMQ DEALER creation/use/destruction stays on the outbox thread. New
    messages get a small burst of immediate reconnect attempts; persistent
    failures are requeued at the tail so one unavailable endpoint cannot starve
    other sessions. A successful ZMQ send is considered reliably queued.
    """

    _IMMEDIATE_ATTEMPTS = 2
    _RETRY_INTERVAL_S = 0.05

    def __init__(self, owner_name: str, *, start: bool = True):
        self._owner_name = owner_name
        self._queue: queue.Queue[Optional[_QueuedMessage]] = queue.Queue()
        self._stop = threading.Event()
        self._state_lock = threading.Lock()
        self._dealers: dict[str, ZMQMessenger] = {}
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._started = False
        if start:
            self.start()

    def start(self) -> None:
        with self._state_lock:
            if self._started:
                return
            if self._stop.is_set():
                raise RuntimeError(f"{self._owner_name} message outbox is stopped")
            self._started = True
            self._thread.start()

    def submit(self, endpoint: str, message: list[bytes]) -> bool:
        if not endpoint:
            raise ValueError(f"{self._owner_name}: peer endpoint is empty")
        with self._state_lock:
            if self._stop.is_set():
                logger.error(
                    f"Cannot queue reliable message for endpoint {endpoint}: "
                    f"{self._owner_name} outbox is shutting down"
                )
                return False
            # Copy the multipart list so callers may safely reuse their object.
            self._queue.put(_QueuedMessage(endpoint, list(message)))
            return True

    def _get_or_connect_dealer(self, endpoint: str) -> ZMQMessenger:
        if endpoint not in self._dealers:
            self._dealers[endpoint] = ZMQMessenger(mode="DEALER", endpoint=endpoint)
        return self._dealers[endpoint]

    def _drop_dealer(self, endpoint: str) -> None:
        dealer = self._dealers.pop(endpoint, None)
        if dealer is None:
            return
        try:
            dealer.stop()
        except Exception as exc:
            logger.warning(
                f"{self._owner_name} outbox failed to close dealer for endpoint {endpoint}: {exc}"
            )

    def _try_send(self, pending: _QueuedMessage) -> bool:
        attempts = self._IMMEDIATE_ATTEMPTS if pending.initial_attempt else 1
        for attempt in range(1, attempts + 1):
            try:
                self._get_or_connect_dealer(pending.endpoint).send(pending.message)
                return True
            except Exception as exc:
                self._drop_dealer(pending.endpoint)
                logger.warning(
                    f"{self._owner_name} reliable send failed for endpoint "
                    f"{pending.endpoint} (attempt {attempt}/{attempts}): {exc}"
                )
        return False

    def process_once(self) -> bool:
        """Process one queued item; return False for the shutdown sentinel."""
        pending = self._queue.get()
        if pending is None:
            return False
        if not self._try_send(pending):
            pending.initial_attempt = False
            if not self._stop.is_set():
                self._queue.put(pending)
            self._stop.wait(self._RETRY_INTERVAL_S)
        return True

    def _run(self) -> None:
        try:
            while self.process_once():
                pass
        finally:
            for endpoint in list(self._dealers):
                self._drop_dealer(endpoint)

    def shutdown(self, timeout: float = 5.0) -> None:
        with self._state_lock:
            if self._stop.is_set():
                return
            self._stop.set()
            if not self._started:
                return
            # FIFO ordering gives every already-queued message one final send
            # attempt before the sentinel terminates the worker.
            self._queue.put(None)
        self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            logger.warning(
                f"{self._owner_name} reliable-message outbox did not terminate within {timeout:g}s"
            )


class SendTaskBase:
    def __init__(self, params: DisaggregatedParams):
        self.status = TaskStatus.INIT
        self._event = threading.Event()
        self._exception: Optional[Exception] = None
        self.lock = threading.Lock()
        self._params = params
        self._unique_rid: Optional[int] = params.disagg_request_id
        self._perf_timer = PerfTimer() if perf_log_manager.enabled else None

    def fail(self, exc: Exception) -> None:
        self._exception = exc
        self.status = TaskStatus.ERROR
        self._event.set()

    def complete(self) -> None:
        self.status = TaskStatus.TRANSFERRED
        self._event.set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Block until terminal state. Returns True if done, False on timeout."""
        return self._event.wait(timeout=timeout)

    @property
    def is_done(self) -> bool:
        return self._event.is_set()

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
        kv_slice: KVSlice,
        params: DisaggregatedParams,
        slice_id: int,
        prompt_len: Optional[int] = None,
        beam_width: int = 1,
    ):
        super().__init__(params)
        self.slice_id = slice_id
        self.transferred_count = 0
        self._slice = kv_slice
        self._prompt_len = prompt_len
        self._beam_width = beam_width


class Sender(SenderBase):
    # Time-to-live for orphaned RecvReqInfo entries (seconds).
    # In gen-first ADP broadcast, non-assigned DP ranks accumulate
    # RecvReqInfo that never gets consumed.  Entries older than this
    # are evicted during periodic sweeps.
    _STALE_REQ_INFO_TTL_S = 120.0
    # Bound synchronous worker retries before handing delivery to the shared
    # reliable outbox.
    _AGENT_RESULT_IMMEDIATE_ATTEMPTS = 2

    def __init__(
        self,
        peer_registrar: PeerRegistrar,
        agent: BaseTransferAgent,
        bounce=None,
    ):
        self._registrar = peer_registrar
        self._device_id = peer_registrar.self_rank_info.device_id
        self._agent = agent
        self._bounce = bounce
        self._peer_requests: dict = {}
        self._peer_requests_timestamps: dict[int, float] = {}  # unique_rid -> insert time
        self._peer_requests_lock = threading.Lock()
        self._messenger = ZMQMessenger(mode="ROUTER")
        self._dealers = {}  # used by listener thread only (single-threaded path)
        self._thread_local = threading.local()  # per-thread DEALER cache for worker threads
        self._sessions = {}  # unique_rid -> TxSession
        self._sessions_lock = threading.Lock()  # Protects sessions and cancel tombstones
        self._pre_cancelled_rids: set[int] = set()
        self._pre_cancelled_timestamps: dict[int, float] = {}
        # A pre-cancelled sender may receive duplicate/late REQUEST_DATA.
        # Remember the terminal replies already emitted so each receiver-side
        # peer reservation is resolved at most once by this path.
        self._cancel_failed_result_keys: set[tuple[int, str, int, int, bool]] = set()
        self._shutdown = False
        self._instance_rank = self._registrar.self_rank_info.instance_rank
        # Guards concurrent add() from the listener thread.
        self._loaded_remote_agents: set[str] = set()
        self._loaded_remote_agents_lock = threading.Lock()
        # NIXL remote-metadata mutation is not safe while getXferStatus() is
        # polling an active request.  The C++ wrapper's shared lock covers
        # submit_transfer_requests(), but the returned status outlives that
        # lock.  Serialize lazy peer loads with the complete submit+wait
        # interval so a first request from another peer cannot invalidate an
        # unrelated transfer already in flight.
        self._agent_operation_gate = _AgentOperationGate()
        self._num_threads = KV_TRANSFER_NUM_THREADS
        self._send_task_queues: List[queue.Queue] = [
            queue.Queue() for _ in range(self._num_threads)
        ]
        # Agent results and CANCEL_SESSION share one reliable, fair outbox.
        self._reliable_message_outbox = _ReliableMessageOutbox("Sender")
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

    def _load_remote_agent_serialized(self, name: str, agent_desc: bytes) -> None:
        with self._agent_operation_gate.metadata():
            self._agent.load_remote_agent(name, agent_desc)

    def _submit_and_wait_agent_transfer(self, request: TransferRequest):
        with self._agent_operation_gate.transfer():
            status = self._agent.submit_transfer_requests(request)
            try:
                completed = status.wait()
                last_status = None
                if not completed:
                    last_status = getattr(status, "last_status_str", lambda: "<no detail>")()
            finally:
                # The pybind status destructor calls releaseXferReq().  Drop
                # the final local reference before releasing the reader gate,
                # so a lazy remote-metadata load cannot race that NIXL call.
                del status
        return completed, last_status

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

    def sweep_stale_req_infos(self):
        """Evict stale request infos and cancel tombstones with no TxSession.

        Called opportunistically from the listener thread when a new REQUEST_DATA
        arrives. With gen-first ADP broadcast, non-assigned DP ranks accumulate
        entries that are never consumed; this sweep prevents unbounded growth.

        A context-first receiver sends REQUEST_DATA only to the ranks that hold
        its request's KV cache, after the context phase produced it. When no
        TxSession has claimed such an entry within the TTL, none ever will (the
        session already ended, or the receiver names a request this rank never
        had), so the receiver is told that the transfer failed instead of
        waiting for data that will not arrive.
        """
        now = time.monotonic()
        orphaned_infos: list[RecvReqInfo] = []
        with self._sessions_lock, self._peer_requests_lock:
            stale_req_rids = [
                rid
                for rid, ts in self._peer_requests_timestamps.items()
                if now - ts > self._STALE_REQ_INFO_TTL_S
            ]
            stale_cancel_rids = [
                rid
                for rid, ts in self._pre_cancelled_timestamps.items()
                if now - ts > self._STALE_REQ_INFO_TTL_S
            ]
            for rid in stale_req_rids:
                if rid not in self._sessions and rid in self._peer_requests:
                    req_info_map = self._peer_requests.pop(rid, None)
                    self._peer_requests_timestamps.pop(rid, None)
                    if req_info_map:
                        orphaned_infos.extend(
                            info for info in req_info_map.values() if not info.need_aux
                        )
                    logger.debug(f"Swept stale RecvReqInfo for rid={rid}")
            for rid in stale_cancel_rids:
                if rid in self._sessions:
                    continue
                self._pre_cancelled_rids.discard(rid)
                self._pre_cancelled_timestamps.pop(rid, None)
                self._cancel_failed_result_keys = {
                    key for key in self._cancel_failed_result_keys if key[0] != rid
                }
                logger.debug(f"Swept stale pre-cancel tombstone for rid={rid}")
        for info in orphaned_infos:
            self._fail_orphaned_receiver(info)

    def _fail_orphaned_receiver(self, info: RecvReqInfo) -> None:
        """Send FAILED for a context-first REQUEST_DATA that no TxSession claimed.

        This resolves the receiver's peer reservation, so its RxSession reports
        the request as failed. The sweep runs on the executor and listener
        threads, so the message goes through the thread-safe outbox.
        """
        logger.warning(
            f"KV transfer request rid={info.unique_rid} from receiver "
            f"{info.instance_name} rank {info.instance_rank} has no TxSession on this "
            f"rank after {self._STALE_REQ_INFO_TTL_S:.0f}s; failing it"
        )
        try:
            peer_ri = self._registrar.get_peer_rank_info(info.instance_name, info.instance_rank)
            message = _make_kv_result_msg(
                self._instance_rank,
                info.unique_rid,
                info.slice_id if info.slice_id is not None else 0,
                True,  # is_last_slice
                AgentResult.FAILED,
            )
            if not self._reliable_message_outbox.submit(peer_ri.self_endpoint, message):
                logger.error(f"Failed to queue FAILED result for orphaned rid={info.unique_rid}")
        except (KeyError, ValueError) as exc:
            # KeyError: the receiver rank never registered with this sender;
            # ValueError: it registered without an endpoint.
            logger.error(f"Failed to notify receiver of orphaned rid={info.unique_rid}: {exc}")

    def setup_session(self, tx_session: "TxSession"):
        unique_rid = tx_session.disagg_request_id
        pre_cancel = False
        with self._sessions_lock:
            self._sessions[unique_rid] = weakref.ref(tx_session)
            if unique_rid in self._pre_cancelled_rids:
                pre_cancel = True
        if pre_cancel:
            tx_session.cancel()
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
        session_ref = self._sessions.get(unique_rid)
        if session_ref is None:
            return None
        session = session_ref()
        if session is None:
            logger.warning(f"TxSession {unique_rid} has been garbage collected")
            return None
        return session

    def _enqueue(self, write_meta: WriteMeta):
        # Route by (unique_rid, peer_rank) so that:
        # - Same peer's slices stay ordered on one thread (is_last_slice correctness)
        # - Different peers can run on different threads (better load balancing)
        thread_idx = hash((write_meta.unique_rid, write_meta.peer_rank)) % self._num_threads
        with self._sessions_lock:
            session = self._get_session(write_meta.unique_rid)
        if session is not None:
            with session.lock:
                # A terminal/closed session no longer exposes source buffers.
                # Still enqueue the metadata so the worker sends FAILED and
                # resolves the receiver's already-dispatched peer reservation.
                if session._terminal_status is None and not session._closed:
                    session._begin_nixl_op_locked()
                    write_meta.owner_session = session
        try:
            self._send_task_queues[thread_idx].put(write_meta)
        except Exception:
            if write_meta.owner_session is not None:
                write_meta.owner_session._finish_nixl_op()
                write_meta.owner_session = None
            raise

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

    def _drop_thread_dealer(self, endpoint: str) -> None:
        """Discard the current thread's failed socket before reconnecting."""
        dealers = getattr(self._thread_local, "dealers", None)
        if not dealers:
            return
        dealer = dealers.pop(endpoint, None)
        if dealer is None:
            return
        try:
            dealer.stop()
        except Exception as exc:
            logger.warning(f"Failed to close agent-result dealer for endpoint {endpoint}: {exc}")

    def _try_send_agent_result(
        self,
        endpoint: str,
        message: list[bytes],
        *,
        attempts: int,
    ) -> bool:
        """Try an agent-result send, rebuilding the thread-local socket on error."""
        for attempt in range(1, attempts + 1):
            try:
                self._get_or_connect_thread_dealer(endpoint).send(message)
                return True
            except Exception as exc:
                self._drop_thread_dealer(endpoint)
                logger.warning(
                    f"Agent-result send failed for endpoint {endpoint} "
                    f"(attempt {attempt}/{attempts}): {exc}"
                )
        return False

    def _send_agent_result(self, endpoint: str, message: list[bytes]) -> bool:
        """Send on the worker fast path, queueing only transport failures.

        Delivery is at-least-once. Receiver result processing is idempotent, so
        retrying after an ambiguous transport failure is safe.
        """
        if self._try_send_agent_result(
            endpoint,
            message,
            attempts=self._AGENT_RESULT_IMMEDIATE_ATTEMPTS,
        ):
            return True
        return self._reliable_message_outbox.submit(endpoint, message)

    def _process_task_queue(self, thread_idx: int):
        device_id = self._device_id
        torch.cuda.set_device(device_id)
        CUASSERT(cudart.cudaSetDevice(device_id))

        task_queue = self._send_task_queues[thread_idx]
        try:
            while True:
                write_meta = task_queue.get()
                if write_meta is None:
                    break
                try:
                    if write_meta.meta_type == WriteMetaType.AUX:
                        logger.debug(
                            f"_process_task_queue[{thread_idx}]: delivering aux task to agent: {write_meta}"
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
                    if write_meta.owner_session is not None:
                        write_meta.owner_session._finish_nixl_op()
                        write_meta.owner_session = None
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
    def _deliver_kv_to_agent(self, write_meta: WriteMeta):
        assert write_meta.src_ptrs.size == write_meta.dst_ptrs.size == write_meta.sizes.size, (
            f"WriteMeta ptr/size mismatch for unique_rid={write_meta.unique_rid}"
        )

        assert write_meta.slice_id is not None
        with self._sessions_lock:
            session = self._get_session(write_meta.unique_rid)
        if session is None:
            msg = (
                f"_deliver_kv_to_agent: TxSession {write_meta.unique_rid} not found or already GC'd"
            )
            logger.error(msg)
            write_meta.task.fail(RuntimeError(msg))
            # REQUEST_DATA was already accepted by this sender. Resolve the
            # receiver reservation even though cancellation/cleanup removed
            # the source session before this queued item reached a worker.
            self._send_agent_result(
                write_meta.peer_endpoint,
                _make_kv_result_msg(
                    self._instance_rank,
                    write_meta.unique_rid,
                    write_meta.slice_id,
                    write_meta.is_last_slice,
                    AgentResult.FAILED,
                ),
            )
            return
        task = session.kv_tasks[write_meta.slice_id]
        timer = task._perf_timer
        if timer:
            timer.record_push_end(write_meta.peer_rank)
        # Hold session.lock to serialize the INIT→TRANSFERRING transition with
        # cancel(): prevents cancel_request() from freeing KV pages while a
        # worker is about to write into them.
        active_nixl_op = write_meta.src_ptrs.size > 0
        with session.lock:
            status = session.status
            if status in (SessionStatus.ERROR, SessionStatus.CANCELLED):
                should_abort = True
            else:
                task.status = TaskStatus.TRANSFERRING
                should_abort = False

        if should_abort:
            logger.warning(
                f"_deliver_kv_to_agent: session {write_meta.unique_rid} already "
                f"in {status.value} state; sending FAILED to receiver"
            )
            # Task may have been enqueued after cancel() already iterated kv_tasks,
            # so its future was never set by cancel(). Set it here as a fallback.
            task.fail(
                RuntimeError(f"session {write_meta.unique_rid} {status.value}, transfer aborted")
            )
            self._send_agent_result(
                write_meta.peer_endpoint,
                _make_kv_result_msg(
                    self._instance_rank,
                    write_meta.unique_rid,
                    write_meta.slice_id,
                    True,  # is_last_slice — ensures receiver resolves its task future
                    AgentResult.FAILED,
                ),
            )
            return

        from .bounce import build_send_request, encode_result_tail

        agent_result = AgentResult.SUCCESS
        send_slot_id = None
        try:
            if active_nixl_op:
                request, send_slot_id = build_send_request(
                    self._bounce,
                    write_meta,
                    lambda: Sender._make_agent_request(write_meta, device_id=self._device_id),
                )
                if timer:
                    timer.record_transfer_start(write_meta.peer_rank)
                completed, last_status = self._submit_and_wait_agent_transfer(request)
                if not completed:
                    agent_result = AgentResult.FAILED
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
                    task.fail(RuntimeError(detail))
        except Exception as exc:
            agent_result = AgentResult.FAILED
            task.fail(exc)
            logger.error(
                f"KV transfer raised for rid={write_meta.unique_rid}, "
                f"peer_rank={write_meta.peer_rank}: {exc}"
            )
        finally:
            if send_slot_id is not None:
                self._bounce.release_send(send_slot_id)
            if timer:
                try:
                    timer.record_transfer_end(write_meta.peer_rank)
                except Exception as exc:
                    logger.warning(
                        f"Failed to record KV transfer end for rid={write_meta.unique_rid}: {exc}"
                    )

        ## TODO: just last slice need to send task state?
        tail = (
            encode_result_tail(write_meta)
            if send_slot_id is not None and agent_result == AgentResult.SUCCESS
            else None
        )
        transfer_size = timer.get_transfer_size(write_meta.peer_rank) if timer else 0
        result_msg = _make_kv_result_msg(
            self._instance_rank,
            write_meta.unique_rid,
            write_meta.slice_id,
            write_meta.is_last_slice,
            agent_result,
            transfer_size=transfer_size,
            tail=tail,
        )
        self._send_agent_result(write_meta.peer_endpoint, result_msg)

        if timer:
            timer.record_task_end(write_meta.peer_rank)
        ri = self._registrar.self_rank_info
        task.print_perf_info(write_meta.peer_rank, ri.instance_name, ri.instance_rank)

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

        logger.debug(
            f"deliver_kv_to_agent completed: unique_rid={write_meta.unique_rid}, "
            f"slice_id={write_meta.slice_id}, agent_result={agent_result}"
        )

    @nvtx_range("_deliver_aux_to_agent")
    def _deliver_aux_to_agent(self, write_meta: WriteMeta):
        session = self._get_session(write_meta.unique_rid)
        if session is None:
            msg = f"_deliver_aux_to_agent: TxSession {write_meta.unique_rid} not found or already GC'd"
            logger.error(msg)
            write_meta.task.fail(RuntimeError(msg))
            self._send_agent_result(
                write_meta.peer_endpoint,
                [
                    MessageType.AUX_AGENT_RESULT,
                    str(self._instance_rank).encode("ascii"),
                    str(write_meta.unique_rid).encode("ascii"),
                    AgentResult.FAILED.value.encode("ascii"),
                ],
            )
            return
        aux_task = session.aux_task
        assert aux_task is not None, f"aux_task is None for session {write_meta.unique_rid}"
        timer = aux_task._perf_timer
        if timer:
            timer.record_push_end(write_meta.peer_rank)

        active_nixl_op = write_meta.src_ptrs.size > 0
        with session.lock:
            status = session.status
            if status in (SessionStatus.ERROR, SessionStatus.CANCELLED):
                should_abort = True
            else:
                aux_task.status = TaskStatus.TRANSFERRING
                should_abort = False

        if should_abort:
            aux_task.fail(
                RuntimeError(
                    f"session {write_meta.unique_rid} {status.value}, aux transfer aborted"
                )
            )
            self._send_agent_result(
                write_meta.peer_endpoint,
                [
                    MessageType.AUX_AGENT_RESULT,
                    str(self._instance_rank).encode("ascii"),
                    str(write_meta.unique_rid).encode("ascii"),
                    AgentResult.FAILED.value.encode("ascii"),
                ],
            )
            return

        agent_result = AgentResult.SUCCESS
        try:
            if active_nixl_op:
                request = Sender._make_agent_request(write_meta, device_id=self._device_id)
                if timer:
                    timer.record_transfer_start(write_meta.peer_rank)
                completed, _ = self._submit_and_wait_agent_transfer(request)
                if not completed:
                    agent_result = AgentResult.FAILED
                    session.set_exception("aux transfer agent request failed")
        except Exception as exc:
            agent_result = AgentResult.FAILED
            aux_task.fail(exc)
            logger.error(
                f"Aux transfer raised for rid={write_meta.unique_rid}, "
                f"peer_rank={write_meta.peer_rank}: {exc}"
            )
        finally:
            if timer:
                try:
                    timer.record_transfer_end(write_meta.peer_rank)
                except Exception as exc:
                    logger.warning(
                        f"Failed to record aux transfer end for rid={write_meta.unique_rid}: {exc}"
                    )

        self._send_agent_result(
            write_meta.peer_endpoint,
            [
                MessageType.AUX_AGENT_RESULT,
                str(self._instance_rank).encode("ascii"),
                str(write_meta.unique_rid).encode("ascii"),
                agent_result.value.encode("ascii"),
            ],
        )

        if timer:
            timer.record_task_end(write_meta.peer_rank)
        ri = self._registrar.self_rank_info
        aux_task.print_perf_info(write_meta.peer_rank, ri.instance_name, ri.instance_rank)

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

    @staticmethod
    def _align_kv_blocks(
        src_block_ids: np.ndarray,
        dst_block_ids: np.ndarray,
        src_token_start: int,
        dst_token_start: int,
        tokens_per_block: int,
        minimum_token_start: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Align src/dst block arrays using explicit token-start positions.

        Both src_token_start and dst_token_start must be block-aligned
        (multiples of tokens_per_block), which is always true for prefix-cache
        boundaries in current KV cache managers. minimum_token_start applies a
        shared lower bound, such as an SWA stale boundary, and trims both arrays
        instead of relabeling their first blocks.

        Returns the (src, dst) sub-arrays that cover the shared token overlap.
        Returns a pair of empty arrays when there is no overlap (i.e. this
        context slice is entirely within generation's already-cached prefix).

        This handles four cases without special-casing:
          1. No prefix cache on either side  → identity (start_token == 0 both)
          2. Context prefix cache (src starts later than 0)  → trim dst head
          3. Generation prefix cache (dst starts later than 0)  → trim src head
          4. Chunked context (each slice has its own token_range)  → correct
             overlap even when the slice is entirely before dst_token_start
        """
        overlap_start = max(src_token_start, dst_token_start, minimum_token_start)
        src_skip = (overlap_start - src_token_start) // tokens_per_block
        dst_skip = (overlap_start - dst_token_start) // tokens_per_block
        n_transfer = min(src_block_ids.size - src_skip, dst_block_ids.size - dst_skip)
        if n_transfer <= 0:
            return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
        return (
            src_block_ids[src_skip : src_skip + n_transfer],
            dst_block_ids[dst_skip : dst_skip + n_transfer],
        )

    @staticmethod
    def _beam0_block_count(block_ids: np.ndarray, total_blocks: int, beam_width: int) -> int:
        """Return the number of beam-0 blocks in a packed 1-D beam layout."""
        if beam_width <= 1 or block_ids.size <= total_blocks:
            return block_ids.size
        return max(0, block_ids.size - (beam_width - 1))

    @staticmethod
    def _helix_windowed_block_ids(
        src_block_ids: np.ndarray,
        total_blocks: int,
        beam_width: int,
        cp_rank: int,
        cp_size: int,
    ) -> np.ndarray:
        """Select the blocks of a windowed (suffix) list owned by one Helix rank.

        The list covers global ordinals ``[total_blocks - k, total_blocks)``;
        rank ``cp_rank`` owns every ordinal congruent to it modulo ``cp_size``.
        """
        k = Sender._beam0_block_count(src_block_ids, total_blocks, beam_width)
        first_ordinal = total_blocks - k
        keep = [i for i in range(k) if (first_ordinal + i) % cp_size == cp_rank]
        return src_block_ids[keep]

    @staticmethod
    def _trim_receiver_window_head(
        src_block_ids: np.ndarray,
        dst_block_ids: np.ndarray,
        peer_window_size: Optional[int],
        beam_width: int,
    ) -> np.ndarray:
        """Drop the receiver's extra leading blocks for a windowed layer group.

        A windowed receiver keeps a larger window when only it runs speculative
        decoding, so its suffix starts earlier and the extra blocks are at the
        head. Both starts are derived from list length, so trimming the tail
        instead would shift every block one position early.

        Non-windowed lists are both trimmed to ceil(prompt_len / tpb) in
        _create_kv_slice, so there dst must not exceed src. A smaller dst
        (generation prefix-cache reuse) is handled via dst_start.
        """
        block_diff = dst_block_ids.size - src_block_ids.size
        if block_diff <= 0:
            return dst_block_ids
        if peer_window_size is None or beam_width > 1:
            raise ValueError(
                f"src/dst block count mismatch: {src_block_ids.size} vs "
                f"{dst_block_ids.size} (dst must not exceed src)"
            )
        return dst_block_ids[block_diff:]

    @nvtx_range("_build_kv_write_meta")
    def _build_kv_write_meta(self, task: KVSendTask, req_info: RecvReqInfo) -> WriteMeta:
        peer_ri = self._registrar.get_peer_rank_info(req_info.instance_name, req_info.instance_rank)
        timer = task._perf_timer
        if timer:
            timer.record_prepare_args_start(peer_ri.instance_rank)
        targets = self._registrar.get_peer_overlap(peer_ri, peer_ri.dp_rank)
        expected_transfers = len(targets.ranks)

        # Aggregate fragment pointers from all matching pool pairs.
        # Each pool pair produces one or more region pairs (rp), each containing
        # a numpy array of src/dst pointers and a uniform bytes_per_region.
        # Fragments of layer groups the receiver bounces on their own go first:
        # the bounce gathers exactly that leading run and writes the rest in place.
        bounce_groups = set(req_info.bounce_layer_groups or ())
        bounced_parts: list[tuple[np.ndarray, np.ndarray, int]] = []
        frag_parts: list[tuple[np.ndarray, np.ndarray, int]] = []
        dst_device_id = peer_ri.device_id
        extractor = self._registrar.self_extractor
        peer_extractor = self._registrar.peer_extractor(
            peer_ri.instance_name, peer_ri.instance_rank
        )
        pool_mapping = self._registrar.get_pool_mapping(peer_ri)
        dst_block_ids_per_groups = req_info.block_ids_per_layer_groups
        src_block_ids_per_groups = task._slice.block_ids_per_layer_groups

        # Aggregate fragments from all matching pools using numpy concatenation.
        # Send ownership is per pool: replicated pools elect one fan-in
        # owner, sharded pools keep head-duplication routing.
        for (self_lg, self_pi), (peer_lg, peer_pi) in pool_mapping.items():
            if not self._registrar.should_send_pool(targets, peer_ri, self_lg, self_pi):
                continue
            src_block_ids = src_block_ids_per_groups[self_lg]
            dst_block_ids = dst_block_ids_per_groups[peer_lg]
            tpb = extractor.page_table.tokens_per_block
            token_range = task._slice.token_range
            lg_info = extractor.page_table.layer_groups[self_lg]
            window_size = getattr(lg_info, "sliding_window_size", None)
            if (
                peer_ri.cp_size > 1
                and self._registrar.self_rank_info.cp_size == 1
                and not getattr(lg_info, "cp_as_tp", False)
            ):
                # Helix: the receiver owns global blocks [cp_rank::cp_size]
                # (same protocol as partition_context_for_helix); block reuse
                # is rejected under helix. Windowed lists are a suffix of the
                # global ordinals, so route them by ordinal, not by position.
                if window_size is None:
                    src_block_ids = src_block_ids[peer_ri.cp_rank :: peer_ri.cp_size]
                else:
                    slice_end = token_range.end if token_range is not None else 0
                    src_block_ids = Sender._helix_windowed_block_ids(
                        src_block_ids,
                        total_blocks=(slice_end + tpb - 1) // tpb,
                        beam_width=task._beam_width,
                        cp_rank=peer_ri.cp_rank,
                        cp_size=peer_ri.cp_size,
                    )

            # Non-windowed lists are both trimmed to ceil(prompt_len / tpb) in
            # _create_kv_slice, so dst must not exceed src. A smaller dst
            # (generation prefix-cache reuse) is handled via dst_start below.
            block_diff = dst_block_ids.size - src_block_ids.size
            if block_diff > 0:
                # A windowed receiver keeps a larger window when only it runs
                # speculative decoding, so its suffix starts earlier. Drop the
                # extra head: dst_start is derived from len(dst), so trimming
                # the tail instead would shift every block by block_diff.
                peer_lg_info = peer_extractor.page_table.layer_groups[peer_lg]
                peer_window = getattr(peer_lg_info, "sliding_window_size", None)
                if peer_window is not None and task._beam_width <= 1:
                    dst_block_ids = dst_block_ids[block_diff:]
                else:
                    raise ValueError(
                        f"src/dst block count mismatch: {src_block_ids.size} vs "
                        f"{dst_block_ids.size} (dst must not exceed src)"
                    )

            # Block lists are the suffix of [..., slice_end); cached prefix
            # is implicit in their size. token_start = (total_blocks - n) * tpb.
            slice_end = token_range.end if token_range is not None else 0
            total_blocks = (slice_end + tpb - 1) // tpb
            src_beam0_blocks = Sender._beam0_block_count(
                src_block_ids, total_blocks, task._beam_width
            )
            dst_beam0_blocks = Sender._beam0_block_count(
                dst_block_ids, total_blocks, task._beam_width
            )
            assert src_beam0_blocks <= total_blocks, (
                f"src beam-0 block list ({src_beam0_blocks}) exceeds total slice "
                f"blocks ({total_blocks}); slice_end={slice_end}, tpb={tpb}"
            )
            assert dst_beam0_blocks <= total_blocks, (
                f"dst beam-0 block list ({dst_beam0_blocks}) exceeds total slice "
                f"blocks ({total_blocks}); slice_end={slice_end}, tpb={tpb}"
            )
            src_start = (total_blocks - src_beam0_blocks) * tpb
            dst_start = (total_blocks - dst_beam0_blocks) * tpb
            minimum_start = req_info.dst_start_token or 0
            if window_size is not None:
                # SWA stale_end uses the request prompt_len (not slice_end —
                # they differ for non-final slices). prompt_len must be plumbed
                # via the session; falling back to slice_end is wrong on
                # non-final slices.
                assert task._prompt_len is not None, (
                    "SWA layer requires session.prompt_len; "
                    "set TxSession(prompt_len=request.prompt_len)."
                )
                stale_end = max(0, (task._prompt_len + 1 - window_size) // tpb)
                minimum_start = max(minimum_start, stale_end * tpb)
            src_block_ids, dst_block_ids = Sender._align_kv_blocks(
                src_block_ids,
                dst_block_ids,
                src_token_start=src_start,
                dst_token_start=dst_start,
                tokens_per_block=tpb,
                minimum_token_start=minimum_start,
            )

            src_region = extractor.extract(src_block_ids, layer_group_id=self_lg, pool_idx=self_pi)
            dst_region = peer_extractor.extract(
                dst_block_ids, layer_group_id=peer_lg, pool_idx=peer_pi
            )
            if token_range is not None:
                token_spec = KVRegionSpec(tokens=IndexRange(token_range.start, token_range.end - 1))
                src_region = src_region._replace(spec=token_spec)
                dst_region = dst_region._replace(spec=token_spec)
            mapper = self._registrar.get_kv_map(peer_ri, (self_lg, self_pi), (peer_lg, peer_pi))
            region_pair = mapper.map(src_region, dst_region)
            region_pairs = region_pair if isinstance(region_pair, list) else [region_pair]
            parts = bounced_parts if peer_lg in bounce_groups else frag_parts
            for rp in region_pairs:
                parts.append(
                    (rp.src.memory.ptrs, rp.dst.memory.ptrs, rp.src.memory.bytes_per_region)
                )

        src_frags, dst_frags, kv_sizes = Sender._concat_frag_parts(bounced_parts + frag_parts)
        num_bounced_frags = sum(int(src.size) for src, _, _ in bounced_parts)

        # handle mamba fragments
        m_src, m_dst, m_sizes = MambaPolicy.collect_frags(
            self_page_table=extractor.page_table,
            peer_page_table=peer_extractor.page_table,
            src_slot=task._slice.mamba_state_index,
            dst_slot=req_info.mamba_state_index,
            self_ri=self._registrar.self_rank_info,
            peer_ri=peer_ri,
        )
        if m_src:
            src_frags = np.concatenate([src_frags, np.array(m_src, dtype=np.int64)])
            dst_frags = np.concatenate([dst_frags, np.array(m_dst, dtype=np.int64)])
            kv_sizes = np.concatenate([kv_sizes, np.array(m_sizes, dtype=np.int64)])

        if timer:
            timer.record_prepare_args_end(peer_ri.instance_rank)
            timer.record_transfer_sizes(peer_ri.instance_rank, int(kv_sizes.sum()), dst_frags.size)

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
            is_last_slice=task._slice.is_last_slice,
            bounce_dst_base=req_info.bounce_dst_base,
            bounce_num_frags=num_bounced_frags if bounce_groups else None,
            bounce_writer_bytes=req_info.bounce_writer_bytes,
        )

    @staticmethod
    def _concat_frag_parts(
        parts: list[tuple[np.ndarray, np.ndarray, int]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Concatenate (src_ptrs, dst_ptrs, bytes_per_region) parts into flat arrays, in order."""
        if not parts:
            empty = np.array([], dtype=np.int64)
            return empty, empty.copy(), empty.copy()
        src_frags = np.concatenate([src for src, _, _ in parts])
        dst_frags = np.concatenate([dst for _, dst, _ in parts])
        # Instead of calling np.full() per region pair to build a size array and
        # then np.concatenate() all of them, build the sizes array in one shot:
        # np.repeat expands each bytes_per_region value by its count, e.g.:
        #   values=[4096, 8192], counts=[100, 200]
        #   → [4096]*100 ++ [8192]*200
        # For 48k+ items this avoids many small allocations in the hot loop.
        counts = [int(src.size) for src, _, _ in parts]
        values = [nbytes for _, _, nbytes in parts]
        kv_sizes = np.repeat(np.array(values, dtype=np.int64), counts)
        return src_frags, dst_frags, kv_sizes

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
        req_infos = list(req_info_snapshot.values())
        for info_idx, info in enumerate(req_infos):
            try:
                if task._perf_timer is not None:
                    task._perf_timer.record_task_start(info.instance_rank)
                if isinstance(task, KVSendTask):
                    trans_meta = self._build_kv_write_meta(task, info)
                else:
                    trans_meta = self._build_aux_write_meta(task, info)
                if task._perf_timer is not None:
                    task._perf_timer.record_push_start(trans_meta.peer_rank)
                self._enqueue(trans_meta)
            except Exception as exc:
                task.fail(exc)
                # The receiver reserved one peer transfer before publishing
                # every RecvReqInfo in this snapshot.  Entries before info_idx
                # already own an enqueued WriteMeta and will report their own
                # terminal result.  This entry and every later one have not
                # been dispatched, so resolve each reservation exactly once
                # before propagating the build/enqueue failure.
                for undispatched_info in req_infos[info_idx:]:
                    self._send_failed_result_to_receiver(
                        undispatched_info,
                        slice_id=(task.slice_id if isinstance(task, KVSendTask) else None),
                        aux=isinstance(task, AuxSendTask),
                    )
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
                case _:
                    logger.error(f"Sender received unknown message type: {msg[0]}")

        self._messenger.start_listener(handle_message)

    def _register_peer_rank(self, _send_id: bytes, message: list[bytes]):
        # Skip late messages so we don't race shutdown's invalidate loop.
        if self._shutdown:
            return
        torch.cuda.set_device(self._device_id)
        CUASSERT(cudart.cudaSetDevice(self._device_id))
        ri: RankInfo = RankInfo.from_bytes(message[1])

        self._registrar.register(ri.instance_name, ri.instance_rank, ri)

        agent_name = ri.instance_name + str(ri.instance_rank)
        logger.debug(f"Loading remote transfer agent descriptor for peer '{agent_name}'")
        self._load_remote_agent_serialized(agent_name, ri.transfer_engine_info)
        with self._loaded_remote_agents_lock:
            self._loaded_remote_agents.add(agent_name)
        logger.debug(
            f"Completed handling REGISTER_RANK_INFO for instance='{ri.instance_name}', rank={ri.instance_rank}"
        )

    def _handle_cancel_session(self, message: list[bytes]):
        unique_rid = int(message[1])
        session = None
        pre_cancel_infos: list[RecvReqInfo] = []
        with self._sessions_lock:
            self._pre_cancelled_rids.add(unique_rid)
            self._pre_cancelled_timestamps[unique_rid] = time.monotonic()
            session_ref = self._sessions.get(unique_rid)
            if session_ref is None:
                with self._peer_requests_lock:
                    req_info_map = self._peer_requests.pop(unique_rid, None)
                    self._peer_requests_timestamps.pop(unique_rid, None)
                    if req_info_map:
                        pre_cancel_infos = list(req_info_map.values())
            else:
                session = session_ref()
                if session is None:
                    with self._peer_requests_lock:
                        req_info_map = self._peer_requests.pop(unique_rid, None)
                        self._peer_requests_timestamps.pop(unique_rid, None)
                        if req_info_map:
                            pre_cancel_infos = list(req_info_map.values())
        if session is not None:
            session.cancel()
            with session.lock:
                need_kv_result = not session.kv_tasks
                need_aux_result = session._need_aux and session.aux_task is None
            if need_kv_result or need_aux_result:
                # cancel() has made future send()/send_aux() calls fail, so no
                # worker can be created for the missing task type.  Remove the
                # saved requests and resolve those reservations directly.
                with self._peer_requests_lock:
                    req_info_map = self._peer_requests.pop(unique_rid, None)
                    self._peer_requests_timestamps.pop(unique_rid, None)
                    direct_infos = list(req_info_map.values()) if req_info_map else []
                for info in direct_infos:
                    self._send_pre_cancel_failed_results(
                        info,
                        send_kv=need_kv_result,
                        send_aux=need_aux_result,
                    )
        else:
            # These REQUEST_DATA messages were accepted, but no TxSession will
            # ever enqueue a worker result on this (possibly non-selected ADP)
            # rank.  Explicitly resolve the receiver's per-peer reservations.
            for info in pre_cancel_infos:
                self._send_pre_cancel_failed_results(info)

    @nvtx_range("_respond_with_kv")
    def _respond_with_kv(self, _send_id: bytes, message: list[bytes]):
        # _sessions_lock prevents a race between session lookup and req_info save.
        # session.lock serializes _enqueue calls from both paths.
        self.sweep_stale_req_infos()
        info: RecvReqInfo = RecvReqInfo.from_bytes(message[1])
        pre_cancelled = False
        with self._sessions_lock:
            session = self._get_session(info.unique_rid)
            if session is None:
                pre_cancelled = info.unique_rid in self._pre_cancelled_rids
                if not pre_cancelled:
                    self._save_peer_req_info(info)
                    return
        if pre_cancelled:
            # CANCEL_SESSION may race ahead of REQUEST_DATA.  Do not retain a
            # request that can never acquire a source session; acknowledge it
            # exactly once instead.
            self._send_pre_cancel_failed_results(info)
            return
        with session.lock:
            terminal = session.status in (
                SessionStatus.ERROR,
                SessionStatus.CANCELLED,
            )
            if terminal:
                with self._peer_requests_lock:
                    existing = self._peer_requests.get(info.unique_rid, {}).get(info.instance_rank)
                    already_known = existing is not None and existing.slice_id == info.slice_id
                tasks = list(session.kv_tasks)
                aux_task_exists = session.aux_task is not None
            else:
                self._save_peer_req_info(info)
                tasks = list(session.kv_tasks)
                if session.aux_task is not None:
                    tasks.append(session.aux_task)
                already_known = False
                aux_task_exists = False
        if terminal:
            # Do not enqueue duplicate work into a cancelled/error session.
            # A previously known request with an existing task already has a
            # queued/active worker which will report its own terminal result;
            # otherwise this late request needs a direct per-peer reply.
            self._send_pre_cancel_failed_results(
                info,
                send_kv=not already_known or not tasks,
                send_aux=(info.need_aux and (not already_known or not aux_task_exists)),
            )
            return
        for task in tasks:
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
            except Exception as exc:
                task.fail(exc)
                session.set_exception(str(exc))
                is_aux = isinstance(task, AuxSendTask)
                self._send_failed_result_to_receiver(
                    info, slice_id=-1 if is_aux else task.slice_id, aux=is_aux
                )
                raise

    def _cancel_failed_result_key(
        self, info: RecvReqInfo, *, aux: bool
    ) -> tuple[int, str, int, int, bool]:
        slice_id = -1 if aux else (info.slice_id if info.slice_id is not None else 0)
        return (
            info.unique_rid,
            info.instance_name,
            info.instance_rank,
            slice_id,
            aux,
        )

    def _send_pre_cancel_failed_result_once(self, info: RecvReqInfo, *, aux: bool) -> bool:
        key = self._cancel_failed_result_key(info, aux=aux)
        with self._peer_requests_lock:
            if key in self._cancel_failed_result_keys:
                return True
            self._cancel_failed_result_keys.add(key)
        sent = self._send_failed_result_to_receiver(
            info,
            slice_id=info.slice_id,
            aux=aux,
        )
        if not sent:
            # A later duplicate CANCEL/REQUEST_DATA may retry a transport
            # failure; successful sends remain idempotent.
            with self._peer_requests_lock:
                self._cancel_failed_result_keys.discard(key)
        return sent

    def _send_pre_cancel_failed_results(
        self,
        info: RecvReqInfo,
        *,
        send_kv: bool = True,
        send_aux: Optional[bool] = None,
    ) -> bool:
        if send_aux is None:
            send_aux = info.need_aux
        sent = True
        if send_kv:
            sent = self._send_pre_cancel_failed_result_once(info, aux=False)
        if send_aux:
            sent = self._send_pre_cancel_failed_result_once(info, aux=True) and sent
        return sent

    def _send_failed_result_to_receiver(
        self,
        info: RecvReqInfo,
        slice_id: Optional[int] = None,
        aux: bool = False,
    ) -> bool:
        try:
            peer_ri = self._registrar.get_peer_rank_info(info.instance_name, info.instance_rank)
            if aux:
                message = [
                    MessageType.AUX_AGENT_RESULT,
                    str(self._instance_rank).encode("ascii"),
                    str(info.unique_rid).encode("ascii"),
                    AgentResult.FAILED.value.encode("ascii"),
                ]
            else:
                resolved_slice_id = (
                    slice_id
                    if slice_id is not None
                    else (info.slice_id if info.slice_id is not None else 0)
                )
                message = _make_kv_result_msg(
                    self._instance_rank,
                    info.unique_rid,
                    resolved_slice_id,
                    True,  # is_last_slice
                    AgentResult.FAILED,
                )
            return self._send_agent_result(peer_ri.self_endpoint, message)
        except Exception as e:
            logger.warning(
                f"_respond_with_kv: failed to abort receiver for rid={info.unique_rid}: {e}"
            )
            return False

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
                message = [MessageType.CANCEL_SESSION, str(unique_rid).encode("ascii")]
                outbox = getattr(self, "_reliable_message_outbox", None)
                accepted = (
                    outbox.submit(peer_ri.self_endpoint, message)
                    if outbox is not None
                    else self._send_agent_result(peer_ri.self_endpoint, message)
                )
                if not accepted:
                    logger.error(f"send_cancel_to_receivers: outbox rejected rid={unique_rid}")
            except Exception as e:
                logger.warning(f"send_cancel_to_receivers: failed for rid={unique_rid}: {e}")

    def shutdown(self):
        if getattr(self, "_shutdown", False):
            return
        self._shutdown = True

        # Quiesce listener before invalidate to avoid set/map mutation races.
        messenger = getattr(self, "_messenger", None)
        if messenger is not None:
            messenger.stop()

        for q in getattr(self, "_send_task_queues", []):
            q.put(None)
        for t in getattr(self, "_worker_threads", []):
            t.join(timeout=5)

        # Workers cannot enqueue any more terminal results after joining. Let
        # the shared result/cancel outbox make one final attempt for every
        # queued message, then stop.
        reliable_outbox = getattr(self, "_reliable_message_outbox", None)
        if reliable_outbox is not None:
            reliable_outbox.shutdown()

        # Snapshot under lock as defense in depth.
        loaded_agents: list[str] = []
        loaded_remote_agents_lock = getattr(self, "_loaded_remote_agents_lock", None)
        if loaded_remote_agents_lock is not None:
            with loaded_remote_agents_lock:
                loaded_remote_agents = getattr(self, "_loaded_remote_agents", set())
                loaded_agents = list(loaded_remote_agents)
                loaded_remote_agents.clear()
        # Invalidate all loaded remote agents to release fabric/POSIX FD resources.
        agent = getattr(self, "_agent", None)
        for agent_name in loaded_agents:
            try:
                if agent is not None:
                    agent.invalidate_remote_agent(agent_name)
            except Exception as e:
                logger.warning(
                    f"Failed to invalidate remote agent '{agent_name}' during shutdown: {e}"
                )
        dealers = getattr(self, "_dealers", {})
        for dealer in dealers.values():
            try:
                dealer.stop()
            except Exception as e:
                logger.warning(f"Failed to stop dealer during Sender shutdown: {e}")
        dealers.clear()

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
    def __init__(
        self,
        request_id: int,
        params: DisaggregatedParams,
        sender: Sender,
        aux_buffer: Optional[AuxBuffer] = None,
        timeout_s: Optional[float] = None,
        prompt_len: Optional[int] = None,
        beam_width: int = 1,
        overall_timeout_s: Optional[float] = None,
    ):
        super().__init__(
            sender,
            SessionArgsBase(params, prompt_len=prompt_len, beam_width=beam_width),
        )
        self._timeout_s = timeout_s
        self._overall_timeout_s = overall_timeout_s
        self._deadline_monotonic_s: Optional[float] = None
        self._need_aux = params.schedule_style == DisaggScheduleStyle.GENERATION_FIRST or (
            aux_buffer is not None and aux_buffer.has_draft_history
        )
        self._sender: Sender  # narrow base class type for Pylance
        self.request_id = request_id
        self._aux_buffer = aux_buffer
        self.aux_slot = aux_buffer.alloc_slot().id if aux_buffer is not None else None
        self.receiver_ready: bool = False
        self.kv_tasks = []
        self.aux_task = None
        self.lock = threading.Lock()
        # TaskStatus is a logical aggregate status and cannot represent
        # concurrent writes to multiple peers: one failed peer may set ERROR
        # while another peer still owns the registered source addresses.
        # Track queued-or-active peer writes independently under ``self.lock``
        # so cancellation cannot unregister source addresses before a queued
        # worker either finishes NIXL or reports FAILED to the receiver.
        self._active_nixl_ops = 0

        self._exception: Optional[Exception] = None
        self._closed = False
        self._terminal_status: Optional[SessionStatus] = None
        self.transfer_start_time = None
        self.transfer_end_time = None
        # Must be last: makes session visible to listener thread,
        # so all attributes above must be initialized first.
        self._sender.setup_session(self)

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
        if self._terminal_status is not None:
            return self._terminal_status
        kv_all_transferred = bool(self.kv_tasks) and all(
            t.status == TaskStatus.TRANSFERRED for t in self.kv_tasks
        )
        if kv_all_transferred:
            if self.aux_task is not None and self.aux_task.status == TaskStatus.TRANSFERRED:
                return SessionStatus.FULLY_TRANSFERRED
            return SessionStatus.KV_TRANSFERRED
        if self.kv_tasks and any(t.status == TaskStatus.TRANSFERRING for t in self.kv_tasks):
            return SessionStatus.TRANSFERRING
        return SessionStatus.READY if self.receiver_ready else SessionStatus.INIT

    def send(self, slice: KVSlice) -> None:
        if self.transfer_start_time is None:
            self.transfer_start_time = tensorrt_llm.bindings.global_steady_clock_now()
        with self.lock:
            if self._terminal_status in (
                SessionStatus.ERROR,
                SessionStatus.CANCELLED,
            ):
                raise RuntimeError(
                    f"TxSession {self.disagg_request_id} is "
                    f"{self._terminal_status.value}; refusing new KV work"
                )
            if not self.kv_tasks:
                overall_timeout_s = self._overall_timeout_s
                if overall_timeout_s is None or overall_timeout_s <= 0:
                    overall_timeout_s = _FALLBACK_TX_OVERALL_TIMEOUT_S
                self._deadline_monotonic_s = time.monotonic() + overall_timeout_s
            params = self._base_args.params
            slice_id = len(self.kv_tasks)
            task = KVSendTask(
                slice,
                params,
                slice_id,
                prompt_len=self._base_args.prompt_len,
            )
            task._unique_rid = self.disagg_request_id
            self.kv_tasks.append(task)
            req_info_snapshot = dict(self._sender._get_req_info(task._unique_rid) or {})
        self._sender.dispatch_task(task, req_info_snapshot)

    def send_aux(self) -> AuxSendTask:
        with self.lock:
            if self._terminal_status in (
                SessionStatus.ERROR,
                SessionStatus.CANCELLED,
            ):
                raise RuntimeError(
                    f"TxSession {self.disagg_request_id} is "
                    f"{self._terminal_status.value}; refusing new aux work"
                )
            if not self._need_aux:
                raise RuntimeError(
                    "Aux transfer requires GENERATION_FIRST scheduling so the "
                    "receiver reserves its destination buffer before dispatch"
                )
            params = self._base_args.params
            task = AuxSendTask(params, self.aux_slot)
            task._unique_rid = self.disagg_request_id
            self.aux_task = task
            req_info_snapshot = dict(self._sender._get_req_info(task._unique_rid) or {})
        self._sender.dispatch_task(task, req_info_snapshot)
        return task

    def pack_aux(self, request: LlmRequest) -> None:
        """Fill the aux buffer slot with token data from the given request."""
        assert self._aux_buffer is not None, "No aux_buffer set for this session"
        assert self.aux_slot is not None, "No aux_slot set for this session"
        self._aux_buffer.fill_slot(self.aux_slot, request)

    def is_completed(self) -> bool:
        """Non-blocking check: has the transfer completed successfully?"""
        status = self.status
        if self._need_aux:
            return status == SessionStatus.FULLY_TRANSFERRED
        return status in (SessionStatus.KV_TRANSFERRED, SessionStatus.FULLY_TRANSFERRED)

    def has_failed(self) -> bool:
        """Non-blocking check: has the transfer failed or been cancelled?"""
        if self.status in (SessionStatus.ERROR, SessionStatus.CANCELLED):
            return True
        if any(task.status == TaskStatus.ERROR for task in self.kv_tasks):
            return True
        return self.aux_task is not None and self.aux_task.status == TaskStatus.ERROR

    def cancel(self) -> None:
        """Cancel the session and notify the remote receiver.

        Safe to call multiple times. TRANSFERRING tasks keep running (mid-write).
        Only INIT tasks have their events signalled immediately.
        The lock serializes with _deliver_kv_to_agent() so has_transferring_tasks()
        is accurate the moment this returns.
        """
        with self.lock:
            if self._terminal_status == SessionStatus.CANCELLED:
                return
            self._terminal_status = SessionStatus.CANCELLED
            exc = RuntimeError(f"TxSession {self.disagg_request_id} cancelled")
            for task in self.kv_tasks:
                if task.status == TaskStatus.INIT:
                    task.fail(exc)
            if self.aux_task is not None and self.aux_task.status == TaskStatus.INIT:
                self.aux_task.fail(exc)
        # Send outside the lock to avoid holding it during I/O.
        self._sender.send_cancel_to_receivers(self.disagg_request_id)

    def has_transferring_tasks(self) -> bool:
        """True while queued/active peer work still owns session buffers.

        cancel_request() must return False while this is True.
        """
        with self.lock:
            return self._active_nixl_ops > 0

    def _begin_nixl_op_locked(self) -> None:
        """Reserve source-address lifetime; caller must hold ``self.lock``."""
        self._active_nixl_ops += 1

    def _finish_nixl_op(self) -> None:
        with self.lock:
            if self._active_nixl_ops <= 0:
                logger.error(f"TxSession {self.disagg_request_id} NIXL operation counter underflow")
                return
            self._active_nixl_ops -= 1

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
            return WaitResult.FAILED
        if not self.kv_tasks:
            return None
        if not blocking:
            has_pending = False
            for task in self.kv_tasks:
                if task.status == TaskStatus.ERROR:
                    return WaitResult.FAILED
                if task.status != TaskStatus.TRANSFERRED:
                    has_pending = True
            if has_pending:
                return None
            if self._need_aux:
                if self.aux_task is None:
                    return None
                if self.aux_task.status == TaskStatus.ERROR:
                    return WaitResult.FAILED
                if self.aux_task.status != TaskStatus.TRANSFERRED:
                    return None
            return WaitResult.COMPLETED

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

        def wait_for_task(task: SendTaskBase) -> WaitResult:
            while True:
                # A task/session terminal state observed at the deadline
                # boundary takes precedence over TIMEOUT.
                if self.has_failed():
                    return WaitResult.FAILED
                if task.status == TaskStatus.TRANSFERRED:
                    return WaitResult.COMPLETED

                remaining_s = None
                if self._deadline_monotonic_s is not None:
                    remaining_s = self._deadline_monotonic_s - time.monotonic()
                    if remaining_s <= 0:
                        # The worker can publish terminal state between the
                        # checks above and the clock read. Preserve boundary
                        # precedence before classifying this as a timeout.
                        if self.has_failed():
                            return WaitResult.FAILED
                        if task.status == TaskStatus.TRANSFERRED:
                            return WaitResult.COMPLETED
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
                # publishing the request to _send_reqs. Once every KV task is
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
                        self._terminal_status = SessionStatus.ERROR
                return WaitResult.FAILED
            result = wait_for_task(self.aux_task)
            if result != WaitResult.COMPLETED:
                return result
        return (
            WaitResult.FAILED
            if self.status in (SessionStatus.ERROR, SessionStatus.CANCELLED)
            else WaitResult.COMPLETED
        )

    def set_exception(self, reason: str = ""):
        msg = f"TxSession {self.disagg_request_id} exception"
        if reason:
            msg += f": {reason}"
        with self.lock:
            self._exception = RuntimeError(msg)
            self._terminal_status = SessionStatus.ERROR
            for task in self.kv_tasks:
                if not task.is_done:
                    task.fail(self._exception)
            if self.aux_task is not None and not self.aux_task.is_done:
                self.aux_task.fail(self._exception)

    @property
    def exception(self) -> Optional[Exception]:
        return self._exception

    def close(self):
        if getattr(self, "_closed", False):
            return
        self._closed = True
        if self._aux_buffer is not None and self.aux_slot is not None:
            self._aux_buffer.free_slot(self.aux_slot)
            self.aux_slot = None
        # Unregister from Sender; keep fields alive for in-flight worker threads.
        if self._sender is not None:
            self._sender.clear_session(self.disagg_request_id)

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc, _tb):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception as e:
            logger.warning(f"TxSession.__del__: exception during close: {e}")


class KVRecvTask:
    def __init__(
        self,
        unique_rid: Optional[int],
        kv_slice: KVSlice,
        slice_id: int,
        params: DisaggregatedParams,
        aux_slot: Optional[int],
    ):
        self._event = threading.Event()
        self.slice_id = slice_id
        self.status = TaskStatus.INIT
        self.expected_transfers = 0
        self.last_slice_count = 0
        # Peers for which REQUEST_DATA was successfully dispatched but no
        # KV_AGENT_RESULT has been received yet.  This deliberately tracks
        # actual dispatches rather than expected topology peers so a partial
        # dispatch failure cannot leave a phantom active write forever.
        self.pending_peer_ranks: set[int] = set()
        self.resolved_peer_ranks: set[int] = set()
        self.aux_reserved_peer_ranks: set[int] = set()
        self.is_broadcast_dispatch = False

        self._unique_rid = unique_rid
        self._kv_slice = kv_slice
        self._params = params
        self._exception: Optional[Exception] = None
        self._aux_slot = aux_slot
        self._perf_timer = PerfTimer() if perf_log_manager.enabled else None

    def fail(self, exc: Exception) -> None:
        self._exception = exc
        self.status = TaskStatus.ERROR
        self._event.set()

    def complete(self) -> None:
        self.status = TaskStatus.TRANSFERRED
        self._event.set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Block until terminal state. Returns True if done, False on timeout."""
        return self._event.wait(timeout=timeout)

    @property
    def is_done(self) -> bool:
        return self._event.is_set()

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
    def __init__(
        self,
        peer_registrar: PeerRegistrar,
        agent: BaseTransferAgent,
        bounce=None,
    ):
        self._registrar = peer_registrar
        self._agent = agent
        self._bounce = bounce
        self._dealers = {}
        self._sender_ep_instance_map = {}
        # info_endpoint -> diagnostic message for peers that failed the
        # compatibility check. Requests targeting such a peer fail fast
        # without re-validating. Executor-thread-only access, no lock (same
        # discipline as _sender_ep_instance_map).
        self._incompatible_peers: dict[str, str] = {}

        self._messenger = ZMQMessenger(mode="ROUTER")
        self._sessions = {}  # unique_rid -> RxSession
        self._sessions_lock = threading.Lock()  # Protects _sessions and _pre_cancelled_rids
        self._pre_cancelled_rids: set[int] = set()
        self._shutdown = False
        self._reliable_message_outbox = _ReliableMessageOutbox("Receiver")

        self._start_listener()
        logger.info(f"Receiver init with endpoint: {self._messenger.endpoint}")

    @property
    def endpoint(self):
        return self._messenger.endpoint

    def shutdown(self):
        if getattr(self, "_shutdown", False):
            return
        self._shutdown = True
        # Quiesce listener callbacks before putting the outbox sentinel behind
        # all already-accepted CANCEL_SESSION messages.
        messenger = getattr(self, "_messenger", None)
        if messenger is not None:
            messenger.stop()
        reliable_outbox = getattr(self, "_reliable_message_outbox", None)
        if reliable_outbox is not None:
            reliable_outbox.shutdown()
        dealers = getattr(self, "_dealers", {})
        for dealer in dealers.values():
            try:
                dealer.stop()
            except Exception as e:
                logger.warning(f"Failed to stop dealer during Receiver shutdown: {e}")
        dealers.clear()

    def clear_session(self, unique_rid: int):
        with self._sessions_lock:
            self._sessions.pop(unique_rid, None)

    def setup_session(self, rx_session: RxSessionBase):
        pre_cancel = False
        with self._sessions_lock:
            self._sessions[rx_session.disagg_request_id] = weakref.ref(rx_session)
            if rx_session.disagg_request_id in self._pre_cancelled_rids:
                pre_cancel = True
                self._pre_cancelled_rids.discard(rx_session.disagg_request_id)
        if pre_cancel:
            rx_session.cancel()

    def _get_session(self, unique_rid: Optional[int]) -> Optional["RxSession"]:
        with self._sessions_lock:
            session_ref = self._sessions.get(unique_rid)
        if session_ref is None:
            return None
        session = session_ref()
        if session is None:
            logger.warning(f"RxSession {unique_rid} has been garbage collected")
            return None
        return session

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
            block_ids_per_layer_groups=task._kv_slice.block_ids_per_layer_groups,
            unique_rid=task._unique_rid,
            dst_start_token=None,
            aux_slot=task._aux_slot,
            mamba_state_index=task._kv_slice.mamba_state_index,
            slice_id=task.slice_id,
            need_aux=(task._params.schedule_style == DisaggScheduleStyle.GENERATION_FIRST),
        )

    @staticmethod
    def _fanin_bounce_safe(
        overlap: PeerOverlap,
        peer_ri: RankInfo,
        receiver_page_table: Optional[KVCachePageTable],
    ) -> bool:
        """Whether multi-writer bounce's equal total//num_writers split is valid for this overlap.
        The split assumes every writer contributes the same size, which holds when:
          * neither side duplicates heads (duplicate_head_factor == peer_duplicate_head_factor == 1)
            -- the senders' should_send_kv uses peer_duplicate_head_factor, so when it is > 1 some
            ranks don't send KV yet still count in expected_transfers, and a live writer overflows
            its slot (e.g. MLA from a TP context server to an attention-DP generation server: one
            of the TP ranks writes every page);
          * the PP layer split is even -- a single PP stage (overlap_pp_size <= 1) is trivially fine;
            for PP fan-in, every overlapping stage must hold the same number of layers
            (peer_ri.layer_num_per_pp all-equal) or per-writer sizes differ. If that full per-stage
            list isn't available (shorter than the fan-in degree), be conservative and fall back.
        Otherwise fall back to the per-fragment path (correct, just not coalesced).
        Equal layer count means equal bytes only when the per-block sizes match; reserve() rejects
        the mismatched case, so this only needs the count to split evenly."""
        if overlap.duplicate_head_factor != 1 or overlap.peer_duplicate_head_factor != 1:
            return False
        if overlap.overlap_pp_size > 1:
            lpp = getattr(peer_ri, "layer_num_per_pp", None)
            if not lpp or len(lpp) < overlap.overlap_pp_size or len(set(lpp)) != 1:
                return False
        # Replicated pools (e.g. MiniMax M3 index-key) are sent by one elected
        # fan-in owner only, so with multiple writers their contributions
        # differ in size and the equal split is invalid. Inspect both endpoints:
        # a masked PP stage may advertise no replicated view even though another
        # stage owns one that is visible in the receiver's page table.
        if len(overlap.ranks) > 1:
            if peer_ri.page_table is not None:
                for layer_group in peer_ri.page_table.layer_groups:
                    if not getattr(layer_group, "cp_as_tp", False):
                        continue
                    draft_tp, _ = MambaPolicy._mamba_tp(peer_ri)
                    if (
                        layer_group.total_kv_head_num is None
                        or layer_group.kv_head_num_per_rank * draft_tp
                        > layer_group.total_kv_head_num
                    ):
                        # Draft head replicas may elect fewer writers than the
                        # target's heads, so their payload shares are unequal.
                        return False
            for page_table in (peer_ri.page_table, receiver_page_table):
                if page_table is None:
                    continue
                for layer_group in page_table.layer_groups:
                    for pool_view in getattr(layer_group, "pool_views", ()):
                        if pool_view.mapper_kind == MapperKind.REPLICATED:
                            return False
        return True

    @staticmethod
    def _drafter_bounce_groups(
        overlap: PeerOverlap,
        pool_mapping: dict,
        receiver_page_table: Optional[KVCachePageTable],
        sender_page_table: Optional[KVCachePageTable],
        block_ids_per_layer_groups: list,
    ) -> List[int]:
        """Receiver drafter (cp_as_tp) layer groups with blocks to receive whose fan-in senders hold
        equal, disjoint slices of the KV heads, so each writes the same bytes and a bounce can split
        the region evenly. Empty if any such group splits otherwise, or under PP fan-in."""
        num_writers = len(overlap.ranks)
        if num_writers <= 1 or overlap.overlap_pp_size > 1:
            return []
        if receiver_page_table is None or sender_page_table is None:
            return []
        groups = set()
        for (self_lg, _), (peer_lg, _) in pool_mapping.items():
            layer_group = receiver_page_table.layer_groups[self_lg]
            if not getattr(layer_group, "cp_as_tp", False):
                continue
            if int(block_ids_per_layer_groups[self_lg].size) == 0:
                continue
            sender_heads = sender_page_table.layer_groups[peer_lg].kv_head_num_per_rank
            if sender_heads * num_writers != layer_group.kv_head_num_per_rank:
                return []
            groups.add(self_lg)
        return sorted(groups)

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
            # is still empty, so no cleanup is needed here.
            logger.error(
                "dispatch_task: context peer incompatible, failing request "
                f"unique_rid={task._unique_rid}: {e}"
            )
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
            task.is_broadcast_dispatch = True
        # TP fan-in splits ONE region equally, so allow it only for a uniform writer set:
        # _fanin_bounce_safe() (TP-by-head / even-PP), and never under ADP broadcast (sender_dp_rank
        # None), where the real writer count exceeds expected_transfers and would overflow the slot.
        topo_overlap = peer_overlap if sender_dp_rank is not None else dp0_overlap
        # Helix writers contribute unequal shares (one KV owner, one state
        # sender, the rest empty), so the fan-in equal split would overflow
        # into neighboring reservations; use the per-fragment path.
        cp_involved = self._registrar.self_rank_info.cp_size > 1 or peer_infos.cp_size > 1
        allow_bounce = task.expected_transfers == 1 or (
            sender_dp_rank is not None
            and not cp_involved
            and self._fanin_bounce_safe(
                topo_overlap,
                peer_infos,
                self._registrar.self_extractor.page_table,
            )
        )
        # Recurrent (mamba/KDA) state rides the SAME coalesced write as the KV blocks (the sender
        # appends its MambaPolicy fragments in _build_kv_write_meta), so the bounce region must be
        # sized for those bytes too or the write would overrun into the neighboring slot.
        extra_bytes = 0
        if receiver_req.mamba_state_index is not None:
            if peer_infos.page_table is None:
                allow_bounce = False  # cannot size the recurrent-state payload
            else:
                # Receiver-local sizing: RankInfoServer runs on ctx rank 0
                # only, so a sender-side simulation under-reserves for every
                # receiver whose paired sender is not rank 0.
                extra_bytes = MambaPolicy.receiver_payload_bytes(
                    sender_page_table=peer_infos.page_table,
                    receiver_page_table=self._registrar.self_extractor.page_table,
                    dst_slot=receiver_req.mamba_state_index,
                )
        # Senders that each hold a slice of a drafter's KV heads write one small fragment per
        # (page, layer, K/V) of its history. Under such a fan-in, bounce the drafter layer groups
        # on their own: every sender writes an equal share, and the target KV and recurrent state
        # go in place in the same write. It takes precedence over the full bounce, whose equal
        # split those differently sized groups and the recurrent state rule out.
        drafter_groups = (
            self._drafter_bounce_groups(
                topo_overlap,
                self._registrar.get_pool_mapping(peer_infos),
                self._registrar.self_extractor.page_table,
                peer_infos.page_table,
                receiver_req.block_ids_per_layer_groups,
            )
            if self._bounce.enabled
            and sender_dp_rank is not None
            and not cp_involved
            and task.expected_transfers > 1
            else []
        )
        if drafter_groups:
            bounced = self._bounce.reserve(
                receiver_req, task.expected_transfers, layer_groups=drafter_groups
            )
        else:
            bounced = allow_bounce and self._bounce.reserve(
                receiver_req, task.expected_transfers, extra_bytes=extra_bytes
            )
        session = self._get_session(task._unique_rid)
        if session is None:
            raise RuntimeError(
                f"dispatch_task: RxSession {task._unique_rid} not found; "
                "session may have been closed before dispatch"
            )
        # Fan-in: each sender gets its own sub-region base (writers must not overwrite); else serialize once.
        fanin_bounce = bounced and task.expected_transfers > 1
        key = (receiver_req.unique_rid, receiver_req.slice_id)
        receiver_req_bytes = None if fanin_bounce else receiver_req.to_bytes()
        successful_dispatches = 0
        for i, rank in enumerate(peer_overlap.ranks):
            endpoint = peer_infos.sender_endpoints[rank]
            if not session.begin_peer_transfer(task.slice_id, rank, endpoint):
                exc = RuntimeError(
                    f"dispatch_task: RxSession {task._unique_rid} was cancelled "
                    f"before dispatch to peer_rank={rank}"
                )
                task.fail(exc)
                raise exc
            if task._perf_timer is not None:
                task._perf_timer.record_task_start(rank)
            if fanin_bounce:
                receiver_req.bounce_dst_base = self._bounce.writer_base(key, i)
                receiver_req_bytes = receiver_req.to_bytes()
            try:
                self._request_sender_data(endpoint, receiver_req_bytes)
            except Exception as exc:
                # The synchronous send did not complete, so this peer cannot
                # own the destination. Keep only earlier successful peer
                # reservations alive for the async cancellation/drain path.
                session.abort_peer_transfer(task.slice_id, rank)
                task.fail(exc)
                logger.error(
                    f"Receiver.dispatch_task failed for rid={task._unique_rid}, "
                    f"peer_rank={rank}, successful_dispatches={successful_dispatches}: {exc}"
                )
                raise
            successful_dispatches += 1
        return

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

            # Recurrent-state (Mamba/KDA) layout gate on the receiver side.
            # The sender-side check (PeerRegistrar.register) runs in the
            # sender's listener thread, where exceptions are only logged, so
            # reject here — before REGISTER_RANK_INFO is even sent, so no
            # dealers are connected and no partial registration happens for
            # the bad peer. The failure is converted to PeerIncompatibleError
            # (handled in dispatch_task) so only requests targeting this peer
            # fail, and cached so later requests fail fast.
            try:
                MambaPolicy.validate_peer_compatible(
                    self._registrar.self_rank_info,
                    sender_info,
                    self._registrar.self_extractor.page_table,
                    sender_info.page_table,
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

    def send_cancel_to_senders(self, unique_rid: int, sender_endpoints: set[str]) -> None:
        """Notify all senders involved in this session to cancel."""
        for endpoint in sender_endpoints:
            try:
                accepted = self._reliable_message_outbox.submit(
                    endpoint,
                    [MessageType.CANCEL_SESSION, str(unique_rid).encode("ascii")],
                )
                if not accepted:
                    logger.error(f"send_cancel_to_senders: outbox rejected rid={unique_rid}")
            except Exception as e:
                logger.warning(f"send_cancel_to_senders: failed for rid={unique_rid}: {e}")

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
                case MessageType.CANCEL_SESSION:
                    try:
                        self._handle_cancel_session(msg)
                    except Exception as e:
                        logger.error(f"Receiver: error handling CANCEL_SESSION: {e}")
                case _:
                    logger.error(f"Receiver received unknown message type: {msg[0]}")
            return True

        self._messenger.start_listener(handle_message)

    def _handle_cancel_session(self, message: list[bytes]):
        unique_rid = int(message[1])
        session = None
        with self._sessions_lock:
            session_ref = self._sessions.get(unique_rid)
            if session_ref is None:
                self._pre_cancelled_rids.add(unique_rid)
            else:
                session = session_ref()
                if session is None:
                    self._pre_cancelled_rids.add(unique_rid)
        if session is not None:
            session.cancel()

    def _process_kv_agent_result(self, _send_id: bytes, message: list[bytes]):
        if message[0] != MessageType.KV_AGENT_RESULT:
            logger.error(
                f"_process_kv_agent_result: unexpected msg_type={message[0]!r}, expected KV_AGENT_RESULT"
            )
            return
        peer_rank, unique_rid, sender_slice_id, is_last_slice, status_code, transfer_size = (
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
            sender_slice_id,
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
    def __init__(
        self,
        request_id: int,
        params: DisaggregatedParams,
        receiver: Receiver,
        aux_buffer: Optional[AuxBuffer] = None,
        timeout_s: Optional[float] = None,
        prompt_len: Optional[int] = None,
        beam_width: int = 1,
    ):
        super().__init__(
            receiver,
            SessionArgsBase(params, prompt_len=prompt_len, beam_width=beam_width),
        )
        self._timeout_s = timeout_s
        self._need_aux = params.schedule_style == DisaggScheduleStyle.GENERATION_FIRST or (
            aux_buffer is not None and aux_buffer.has_draft_history
        )
        self._receiver: Receiver  # narrow base class type for Pylance
        self.request_id = request_id
        self._aux_buffer = aux_buffer
        self.aux_slot = aux_buffer.alloc_slot().id if aux_buffer is not None else None
        self._exception: Optional[Exception] = None
        self._closed = False
        self._terminal_status: Optional[SessionStatus] = None
        self.transfer_start_time = None
        self.transfer_end_time = None
        self.kv_cache_size_bytes: int = 0
        self._kv_tasks: list[KVRecvTask] = []
        self._aux_count = 0
        self._aux_status: TaskStatus = TaskStatus.INIT
        self._pending_aux_peer_ranks: set[int] = set()
        self._resolved_aux_peer_ranks: set[int] = set()
        self._sender_endpoints: set[str] = set()
        # Error-triggered ADP cancellation is endpoint-idempotent. Sender
        # notifications are claimed under ``lock`` and sent after releasing it.
        self._failure_cancelled_sender_endpoints: set[str] = set()
        self.lock = threading.Lock()
        # See TxSession._active_nixl_ops.  On the receiver side each
        # successfully dispatched peer request conservatively owns one
        # destination operation until its agent-result message arrives.
        self._active_nixl_ops = 0
        self._receiver.setup_session(self)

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
        if self._terminal_status is not None:
            return self._terminal_status
        if self._exception is not None or any(t.status == TaskStatus.ERROR for t in self._kv_tasks):
            return SessionStatus.ERROR
        if self._kv_tasks:
            kv_all_transferred = all(t.status == TaskStatus.TRANSFERRED for t in self._kv_tasks)
            if kv_all_transferred and self._aux_status == TaskStatus.TRANSFERRED:
                return SessionStatus.FULLY_TRANSFERRED
            if kv_all_transferred:
                return SessionStatus.KV_TRANSFERRED
            if any(t.status == TaskStatus.TRANSFERRING for t in self._kv_tasks):
                return SessionStatus.TRANSFERRING
        return SessionStatus.INIT

    def begin_peer_transfer(self, slice_id: int, peer_rank: int, sender_endpoint: str) -> bool:
        """Reserve destination lifetime before dispatching REQUEST_DATA.

        Returns False when cancellation/error won the race, in which case the
        caller must not contact the sender.
        """
        with self.lock:
            if self._terminal_status in (SessionStatus.ERROR, SessionStatus.CANCELLED):
                return False
            task = self._kv_tasks[slice_id]
            if peer_rank in task.pending_peer_ranks:
                raise RuntimeError(
                    f"duplicate peer dispatch for request {self.request_id}, "
                    f"slice={slice_id}, peer_rank={peer_rank}"
                )
            task.pending_peer_ranks.add(peer_rank)
            reserve_aux = (
                self._need_aux
                and peer_rank not in self._pending_aux_peer_ranks
                and peer_rank not in self._resolved_aux_peer_ranks
            )
            if reserve_aux:
                self._pending_aux_peer_ranks.add(peer_rank)
                task.aux_reserved_peer_ranks.add(peer_rank)
            task.status = TaskStatus.TRANSFERRING
            self._sender_endpoints.add(sender_endpoint)
            self._active_nixl_ops += 1 + int(reserve_aux)
            return True

    def abort_peer_transfer(self, slice_id: int, peer_rank: int) -> None:
        """Undo a reservation whose REQUEST_DATA send raised synchronously."""
        with self.lock:
            task = self._kv_tasks[slice_id]
            if peer_rank not in task.pending_peer_ranks:
                return
            task.pending_peer_ranks.remove(peer_rank)
            op_count = 1
            if peer_rank in task.aux_reserved_peer_ranks:
                task.aux_reserved_peer_ranks.remove(peer_rank)
                if peer_rank in self._pending_aux_peer_ranks:
                    self._pending_aux_peer_ranks.remove(peer_rank)
                    op_count += 1
            if self._active_nixl_ops < op_count:
                logger.error(f"RxSession {self.disagg_request_id} NIXL operation counter underflow")
                return
            self._active_nixl_ops -= op_count

    def _discard_broadcast_kv_phantoms_locked(self, task: KVRecvTask) -> None:
        """Drop non-selected ADP broadcast peers after all real responders reply."""
        if (
            not task.is_broadcast_dispatch
            or self._terminal_status in (SessionStatus.ERROR, SessionStatus.CANCELLED)
            or len(task.resolved_peer_ranks) < task.expected_transfers
        ):
            return
        phantom_count = len(task.pending_peer_ranks)
        if phantom_count == 0:
            return
        task.pending_peer_ranks.clear()
        self._active_nixl_ops = max(0, self._active_nixl_ops - phantom_count)

    def _discard_broadcast_aux_phantoms_locked(self, task: KVRecvTask) -> None:
        if (
            not task.is_broadcast_dispatch
            or self._terminal_status in (SessionStatus.ERROR, SessionStatus.CANCELLED)
            or len(self._resolved_aux_peer_ranks) < task.expected_transfers
        ):
            return
        phantom_count = len(self._pending_aux_peer_ranks)
        if phantom_count == 0:
            return
        phantom_ranks = set(self._pending_aux_peer_ranks)
        self._pending_aux_peer_ranks.clear()
        for kv_task in self._kv_tasks:
            kv_task.aux_reserved_peer_ranks.difference_update(phantom_ranks)
        self._active_nixl_ops = max(0, self._active_nixl_ops - phantom_count)

    def _claim_broadcast_failure_cancel_locked(self, task: KVRecvTask) -> set[str]:
        """Claim sender endpoints that still need ERROR-path cancellation."""
        if not task.is_broadcast_dispatch or self._terminal_status != SessionStatus.ERROR:
            return set()
        endpoints = self._sender_endpoints.difference(self._failure_cancelled_sender_endpoints)
        self._failure_cancelled_sender_endpoints.update(endpoints)
        return endpoints

    def receive(self, slice: KVSlice) -> None:
        if self.transfer_start_time is None:
            self.transfer_start_time = tensorrt_llm.bindings.global_steady_clock_now()
        params = self._base_args.params
        slice_id = len(self._kv_tasks)
        task = KVRecvTask(
            self.disagg_request_id,
            slice,
            slice_id,
            params,
            aux_slot=self.aux_slot,
        )
        self._kv_tasks.append(task)
        self._receiver.dispatch_task(task)

    def process_kv_agent_result(
        self,
        peer_rank: int,
        sender_slice_id: int,
        is_last_slice: bool,
        status: AgentResult,
        dst_ptrs=None,
        sizes=None,
        src_base=None,
        transfer_size: int = 0,
    ):
        cancel_endpoints: set[str] = set()
        with self.lock:
            self.kv_cache_size_bytes += transfer_size
            assert sender_slice_id < len(self._kv_tasks), (
                f"Receiver got slice_id={sender_slice_id} from sender but only has "
                f"{len(self._kv_tasks)} receive task(s) for request {self.request_id}. "
                f"Sender/receiver slice count mismatch."
            )
            task = self._kv_tasks[sender_slice_id]
            if peer_rank not in task.pending_peer_ranks:
                kind = "duplicate" if peer_rank in task.resolved_peer_ranks else "unexpected"
                logger.warning(
                    f"RxSession {self.request_id} ignoring {kind} KV result for "
                    f"slice={sender_slice_id}, peer_rank={peer_rank}"
                )
                return
            try:
                if status == AgentResult.SUCCESS:
                    from .bounce import scatter_write_result

                    on_done = None
                    if is_last_slice:
                        task.last_slice_count += 1
                        if task.last_slice_count == task.expected_transfers:
                            request_id = self.request_id

                            def on_done(
                                success,
                                task=task,
                                peer_rank=peer_rank,
                                sender_slice_id=sender_slice_id,
                                request_id=request_id,
                            ):
                                if not success:
                                    task.fail(
                                        RuntimeError(
                                            f"KV bounce scatter failed for request {request_id} "
                                            f"slice={sender_slice_id}"
                                        )
                                    )
                                    return
                                if task.status == TaskStatus.ERROR:
                                    return
                                task.complete()
                                # Transfer end for perf/time-sync is valid only
                                # after the bounce data has landed in the real KV pool.
                                if all(t.status == TaskStatus.TRANSFERRED for t in self._kv_tasks):
                                    self.transfer_end_time = (
                                        tensorrt_llm.bindings.global_steady_clock_now()
                                    )
                                logger.debug(
                                    f"KV transfer complete for request {request_id} "
                                    f"slice={sender_slice_id}"
                                )
                                if task._perf_timer is not None:
                                    task._perf_timer.record_task_end(peer_rank)
                                ri = self._receiver._registrar.self_rank_info
                                task.print_perf_info(peer_rank, ri.instance_name, ri.instance_rank)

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
                        f"KV transfer failed for request {self.request_id} slice={sender_slice_id} "
                        f"peer_rank={peer_rank} is_last_slice={is_last_slice} "
                        f"(reported by remote agent; see sender-side log for nixl_status)"
                    )
                    logger.error(detail)
                    task.fail(RuntimeError(detail))
                    if self._terminal_status is None:  # Don't overwrite CANCELLED with ERROR
                        self._terminal_status = SessionStatus.ERROR
                else:
                    raise ValueError(
                        f"Session {self.request_id} received unknown task status: {status.value}"
                    )
            finally:
                # A result is sent only after the remote submit/wait path has
                # stopped using our destination. Resolve this peer exactly
                # once even when result processing itself raises.
                task.pending_peer_ranks.remove(peer_rank)
                task.resolved_peer_ranks.add(peer_rank)
                if self._active_nixl_ops <= 0:
                    logger.error(
                        f"RxSession {self.disagg_request_id} NIXL operation counter underflow"
                    )
                else:
                    self._active_nixl_ops -= 1
                self._discard_broadcast_kv_phantoms_locked(task)
                cancel_endpoints = self._claim_broadcast_failure_cancel_locked(task)
        if cancel_endpoints:
            # Never perform messaging I/O while holding the session lock.
            self._receiver.send_cancel_to_senders(self.disagg_request_id, cancel_endpoints)

    def process_aux_agent_result(self, peer_rank: int, status: AgentResult):
        # Aux is session-level (not per-slice); expected_transfers is identical
        # across all kv_tasks, so any task provides the right count.
        cancel_endpoints: set[str] = set()
        with self.lock:
            if peer_rank not in self._pending_aux_peer_ranks:
                kind = "duplicate" if peer_rank in self._resolved_aux_peer_ranks else "unexpected"
                logger.warning(
                    f"RxSession {self.request_id} ignoring {kind} aux result "
                    f"from peer_rank={peer_rank}"
                )
                return
            if not self._kv_tasks:
                logger.warning(
                    f"Aux result received before any KV tasks for request {self.request_id}"
                )
                self._pending_aux_peer_ranks.remove(peer_rank)
                self._resolved_aux_peer_ranks.add(peer_rank)
                if self._active_nixl_ops > 0:
                    self._active_nixl_ops -= 1
                return
            task = self._kv_tasks[0]
            try:
                if status == AgentResult.SUCCESS:
                    self._aux_count += 1

                    if self._aux_count == task.expected_transfers:
                        self._aux_status = TaskStatus.TRANSFERRED
                    elif self._aux_count > task.expected_transfers:
                        self._aux_status = TaskStatus.ERROR
                        self._exception = RuntimeError(
                            f"Session {self.request_id} received too many aux transfers"
                        )
                        if self._terminal_status is None:
                            self._terminal_status = SessionStatus.ERROR
                        logger.error(str(self._exception))
                elif status == AgentResult.FAILED:
                    self._aux_status = TaskStatus.ERROR
                    self._exception = RuntimeError(f"Session {self.request_id} aux transfer failed")
                    if self._terminal_status is None:
                        self._terminal_status = SessionStatus.ERROR
                else:
                    raise ValueError(
                        f"Session {self.request_id} received unknown aux send status: {status}"
                    )
            finally:
                self._pending_aux_peer_ranks.remove(peer_rank)
                self._resolved_aux_peer_ranks.add(peer_rank)
                for kv_task in self._kv_tasks:
                    kv_task.aux_reserved_peer_ranks.discard(peer_rank)
                if self._active_nixl_ops <= 0:
                    logger.error(
                        f"RxSession {self.disagg_request_id} NIXL operation counter underflow"
                    )
                else:
                    self._active_nixl_ops -= 1
                self._discard_broadcast_aux_phantoms_locked(task)
                cancel_endpoints = self._claim_broadcast_failure_cancel_locked(task)
        if cancel_endpoints:
            # Never perform messaging I/O while holding the session lock.
            self._receiver.send_cancel_to_senders(self.disagg_request_id, cancel_endpoints)

    @property
    def exception(self) -> Optional[Exception]:
        return self._exception

    def unpack_aux(self, request: LlmRequest) -> None:
        """Read token data from the aux buffer slot into the given request."""
        assert self._aux_buffer is not None, "No aux_buffer set for this session"
        assert self.aux_slot is not None, "No aux_slot set for this session"
        if self._aux_buffer.has_draft_history:
            self.unpack_draft_history(request)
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

    def unpack_draft_history(self, request: LlmRequest) -> None:
        """Read standalone history without changing context-first token fields."""
        if self._aux_buffer is None or self.aux_slot is None:
            raise ValueError("Standalone draft transfer requires an auxiliary buffer slot")
        request.py_draft_transfer_history = self._aux_buffer.get_slot_draft_history(self.aux_slot)

    def is_completed(self) -> bool:
        """Non-blocking check: has the transfer completed successfully?"""
        status = self.status
        if self._need_aux:
            return status == SessionStatus.FULLY_TRANSFERRED
        return status in (SessionStatus.KV_TRANSFERRED, SessionStatus.FULLY_TRANSFERRED)

    def has_failed(self) -> bool:
        """Non-blocking check: has the transfer failed or been cancelled?"""
        return self.status in (SessionStatus.ERROR, SessionStatus.CANCELLED)

    def cancel(self) -> None:
        """Cancel the session and notify the remote sender.

        Safe to call multiple times. TRANSFERRING tasks keep running (mid-write).
        Only INIT tasks have their events signalled immediately.
        The lock serializes with process_kv_agent_result() / process_aux_agent_result().
        """
        with self.lock:
            if self._terminal_status == SessionStatus.CANCELLED:
                return
            if self._terminal_status == SessionStatus.ERROR:
                # Preserve the diagnostically useful ERROR while still
                # notifying any endpoints not covered by failure fan-out.
                endpoints = self._sender_endpoints.difference(
                    self._failure_cancelled_sender_endpoints
                )
                self._failure_cancelled_sender_endpoints.update(endpoints)
            else:
                self._terminal_status = SessionStatus.CANCELLED
                exc = RuntimeError(f"RxSession {self.disagg_request_id} cancelled")
                for task in self._kv_tasks:
                    if task.status == TaskStatus.INIT:
                        task.fail(exc)
                endpoints = set(self._sender_endpoints)
        # Send outside the lock to avoid holding it during I/O.
        if endpoints:
            self._receiver.send_cancel_to_senders(self.disagg_request_id, endpoints)

    def has_transferring_tasks(self) -> bool:
        """True while any dispatched peer may still own destination buffers.

        cancel_request() must return False while this is True.
        """
        with self.lock:
            return self._active_nixl_ops > 0

    def wait_complete(self, blocking: bool = False) -> Optional[WaitResult]:
        """Poll or block until transfer completes.

        With blocking=False (default): polls non-blockingly; returns None if
        any KV task or aux is not yet done — caller should re-poll next cycle.
        With blocking=True: waits up to _timeout_s for each task.
        Returns WaitResult.COMPLETED on full success, WaitResult.FAILED on error/timeout.
        """
        if not blocking:
            # Use task.status instead of task.wait(timeout=0): task.complete()
            # sets status before event, so a GIL switch between the two steps
            # can cause asymmetric TP-rank completion and an allgather deadlock.
            for task in self._kv_tasks:
                if task.status == TaskStatus.TRANSFERRED:
                    continue
                if task.status == TaskStatus.ERROR:
                    return WaitResult.FAILED
                return None  # task not yet done; re-poll next cycle
        else:
            timeout = self._timeout_s
            for task in self._kv_tasks:
                done = task.wait(timeout=timeout)
                if not done:
                    return WaitResult.FAILED  # timeout
                if task.status == TaskStatus.ERROR:
                    return WaitResult.FAILED
        if self._need_aux:
            while True:
                status = self.status
                if status == SessionStatus.FULLY_TRANSFERRED:
                    return WaitResult.COMPLETED
                elif status in (SessionStatus.ERROR, SessionStatus.CANCELLED):
                    return WaitResult.FAILED
                if not blocking:
                    return None  # KV done, aux still in flight; re-poll next cycle
                time.sleep(0.001)
        return WaitResult.COMPLETED

    def close(self):
        if getattr(self, "_closed", False):
            return
        self._closed = True
        if self._aux_buffer is not None and self.aux_slot is not None:
            self._aux_buffer.free_slot(self.aux_slot)
            self.aux_slot = None
        # Unregister from Receiver; keep fields alive for in-flight listener messages.
        if self._receiver is not None:
            # Reclaim any bounce region still live at teardown (closed mid-transfer) so it isn't
            # leaked; a no-op for finished or non-bounce transfers.
            for task in self._kv_tasks:
                self._receiver._bounce.orphan_reservation((self.disagg_request_id, task.slice_id))
            self._receiver.clear_session(self.disagg_request_id)

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc, _tb):
        self.close()

    def __del__(self):
        try:
            self.close()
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


def _create_nixl_agent(name: str, rank: int, world_size: int) -> NixlTransferAgent:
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
        **kwargs,
    )


def _make_aux_buffer(
    kvm: KVCacheManager, max_slots: int, max_draft_len: Optional[int] = None
) -> Optional[AuxBuffer]:
    draft_history = bool(getattr(kvm, "draft_layer_ids", ()))
    if max_slots <= 0:
        if draft_history:
            raise ValueError("Standalone draft transfer requires auxiliary buffer slots")
        return None
    if max_draft_len is None:
        max_draft_len = max(0, int(getattr(kvm, "max_draft_len", 0)))
    return AuxBuffer(
        max_slot_num=max_slots,
        beam_width=max(1, int(getattr(kvm, "max_beam_width", 1))),
        max_draft_len=max_draft_len,
        device="cpu",
        draft_history=draft_history,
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


class TransferWorker:
    def __init__(self, config: TransferWorkerConfig):
        self._config = config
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
        if getattr(kvm, "fp4_mla_scale_mode", None) is not None:
            # A non-default FP4 MLA global-scale mode; the peers check that theirs matches.
            self._rank_info.attention.fp4_mla_scale_mode = kvm.fp4_mla_scale_mode
        self._setup_peer_infrastructure(kvm)
        self._setup_transfer_engine()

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
            beam_width=request.py_beam_width,
            overall_timeout_s=self._config.tx_overall_timeout_s,
        )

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
            beam_width=request.py_beam_width,
        )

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
        )
        self._registered_mem: list = []
        try:
            self._register_kv_cache()
            if self._aux_buffer is not None:
                self._register_aux_buffer()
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
            self._sender = Sender(self._peer_registrar, self._agent, bounce=self._bounce)
            self._receiver = Receiver(self._peer_registrar, self._agent, bounce=self._bounce)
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

    def shutdown(self):
        if getattr(self, "_shutdown", False):
            return
        self._shutdown = True
        # Use getattr guards: __init__ may have failed partway, leaving some
        # attributes unset.  Without them, __del__ -> shutdown() raises
        # AttributeError and ZMQ resources from already-created sub-objects
        # are never cleaned up.
        rank_info_server = getattr(self, "_rank_info_server", None)
        if rank_info_server is not None:
            rank_info_server.shutdown()
        sender = getattr(self, "_sender", None)
        if sender is not None:
            sender.shutdown()
        receiver = getattr(self, "_receiver", None)
        if receiver is not None:
            receiver.shutdown()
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

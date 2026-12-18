# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""
This file contains the primary interface for the KV Cache Connector.

The KV Cache Connector is a component that allows for remote KV cache access.
It is responsible for:
- Orchestrating the loading and saving of KV cache blocks.
- Managing asynchronous block tx/rx.

It can be used to provide functionalities such as:
1. Disagg
2. KV offload/onboard
3. KV cache sharing
4. P2P KV cache transfer
etc.

The Connector API is split into two parts:
1. The scheduler, which is responsible for orchestration, and building metadata for the workers.
2. The worker, which performs and monitors transfers indicated by the scheduler's metadata.

To implement a custom KV connector, you need to implement both the scheduler and worker-side interfaces.
"""

import contextlib
import copy
import faulthandler
import hashlib
import os
import pickle  # nosec B403 - only the leader's own MPI broadcast is unpickled
import sys
import threading
import time
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Dict, Iterable, List, Optional, Set, Tuple, TypeVar

import torch

from tensorrt_llm._utils import (
    global_mpi_size,
    mpi_allgather,
    mpi_broadcast,
    mpi_comm,
    mpi_rank,
    mpi_world_size,
)
from tensorrt_llm.bindings import LlmRequestState
from tensorrt_llm.bindings.internal.batch_manager import (
    KvCacheConnectorManager as KvCacheConnectorManagerCpp,
)
from tensorrt_llm.bindings.internal.batch_manager import LlmRequest
from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
from tensorrt_llm.logger import logger

from ..llm_request import get_draft_token_length
from ..scheduler import ScheduledRequests
from .prefix_load_completion import PrefixLoadCompletionTracker

if TYPE_CHECKING:
    from ..resource_manager import KVCacheManager
    from .kv_cache_layout import KvCacheLayout

#: TLLM_HOST_PHASE_FORWARD_SUBS=1 (py_executor's forward sub-timers): the per-layer hooks' halves as their own
#: sub-timers too, layer_hooks.pre (the layer's load wait, and an in-pass load's landing wait) and layer_hooks.post
#: (the layer's save), inside layer_hooks. Read once; diagnostic only.
_FORWARD_SUBS = os.environ.get("TLLM_HOST_PHASE_FORWARD_SUBS", "0") == "1"

#: Opt-in (default off; attention DP): the completion step that runs right before an iteration schedules
#: (`apply_local_prefix_load_completions`) first collects the prefix loads the worker finished since the last
#: iteration's tail. Today a load is taken up only at the tail (`get_finished`), which runs right after the previous
#: step's results come back; one that lands after it waits a whole iteration before its first chunk can be scheduled.
#: Rank-local under attention DP (a rank's reservations are its own; the tracker exchanges nothing). Counts per
#: collection point are logged once per PREFIX_LANDING_LOG_S.
PREFIX_LANDING_POLL_ENV = "TRTLLM_KV_CONNECTOR_PREFIX_LANDING_POLL"
#: In-pass prefix loads (connectors/landing_gate.py): set to 1 for one INFO line per in-pass request once its load is
#: settled -- its request id (the router's disaggregated request id), prompt length, loaded prefix range, pass, outcome
#: (landed / failed / dropped) and the epoch time -- so a client's requests can be matched to the in-pass loads they
#: had (default off; decision-neutral).
IN_PASS_TRACE_ENV = "TRTLLM_KV_CONNECTOR_IN_PASS_TRACE"  # nosec B105
PREFIX_LANDING_LOG_S = 60.0
#: Once a pass that computed over in-pass loads completed on the GPU, how long settling gives a load's host-side
#: judgment (its loader checks the post-load scan after the issue) before the load counts as failed.
LANDING_JUDGE_WAIT_S = 5.0


# `logger.warning_once` key for the KVCacheManagerV2 retention diagnostic
# emitted by `KvCacheConnectorSchedulerOutputRequest.update_and_build_data`.
# `log_once` marks a key as seen before consulting the log level
# (tensorrt_llm/logger.py:284-287), so the key survives a run that printed
# nothing; a test that wants to observe the warning has to clear it first.
V2_RETENTION_IGNORED_LOG_KEY = "kv_connector_v2_retention_config_ignored"

_SchedulerResult = TypeVar("_SchedulerResult")

#: With ``context_only`` set, ``1`` lets an aggregated server run the connector
#: on prompt (context) passes only, skipping generation requests instead of
#: failing on them. For bring-up and tests (a single-node store check).
CONTEXT_ONLY_AGG_ENV = "TRTLLM_KV_CONNECTOR_CONTEXT_ONLY_AGG"

#: ``1`` (off by default): the TP leader keeps the connector metadata object it built instead of
#: unpickling its own broadcast. mpi4py's pkl5 ``bcast`` returns ``loads(dumps(obj))`` on the root
#: too, so the leader paid for a full unpickle of every iteration's load/save lists (~6 ms/iter on
#: a TEP4 store ctx). With this on, the leader pickles once and
#: broadcasts the bytes, and the other ranks unpickle them: they get the same object graph as
#: before. Only the metadata broadcasts use it; the builder hands the object over and no longer
#: touches it (the metadata is built fresh every iteration).
META_BCAST_KEEP_ROOT_ENV = "TRTLLM_KV_CONNECTOR_META_BCAST_KEEP_ROOT"

#: ``1`` (off by default): `KvCacheConnectorManager.get_finished` agrees on finished saves/loads through a pipelined,
#: fixed-size round instead of a blocking pickled ``mpi_allgather`` every iteration. Each call completes the round the
#: previous call started (every rank started it then, so it has normally landed), extracts what every rank reported,
#: and starts the next round with this rank's locally finished ids as one non-blocking ``Iallgather`` on a duplicated
#: communicator. No round is started while nothing is registered (no new, pending or locally finished request): that
#: set is the same on every rank (registrations are leader decisions, removals follow the gathered intersection), so
#: every rank skips alike. Outcomes are unchanged; a finished save (or async load) is applied at most one call later
#: (its pages are released one iteration later). TP only (attention DP has no allgather here).
FINISHED_PIPELINED_ENV = "TRTLLM_KV_CONNECTOR_FINISHED_PIPELINED"
# Diagnostic (default off): record the request id of every leader-run reservation, so the scheduler can log, per pass
# and rank, which leader collectives it entered (scheduler_v2 SPF trace). Ranks that disagree there would hang.
COLLECTIVE_TRACE_ENV = "TRTLLM_SCHED_COLLECTIVE_TRACE"
_COLLECTIVE_TRACE = os.environ.get(COLLECTIVE_TRACE_ENV, "0") == "1"
#: Seconds (off by default, 0), diagnosis: how long a host collective of the KV connector (the leader broadcast,
#: the store lookup's allreduce, the lookup entry check) may take before this rank declares it stuck. A daemon thread
#: watches the collective in progress; past the deadline it logs ``LOOKUP_COLLECTIVE_STUCK`` (the site, its context,
#: and the last `COLLECTIVE_RING` lookups this rank entered as ``LOOKUP_COLLECTIVE_RING`` lines), dumps every thread's
#: Python stack (faulthandler) and ends the process with exit code `COLLECTIVE_STUCK_EXIT`: a collective the ranks
#: entered differently fails loudly at a named site instead of stalling the server in silence. No cost on the happy
#: path beyond two attribute writes per collective.
COLLECTIVE_TIMEOUT_ENV = "TRTLLM_MOONCAKE_STORE_COLLECTIVE_TIMEOUT_S"
COLLECTIVE_STUCK_EXIT = 86
COLLECTIVE_RING = 64


class _CollectiveWatch:
    """`COLLECTIVE_TIMEOUT_ENV`: the collective this rank is in, a ring of recent lookups, and the watchdog thread."""

    def __init__(
        self, timeout_s: float, exit_fn=os._exit, dump_fn=None, poll_s: Optional[float] = None
    ) -> None:
        self.timeout_s = float(timeout_s)
        self.current = None  # (site, started, context)
        self.ring = deque(maxlen=COLLECTIVE_RING)
        self.rank = None
        self.fired = False
        self._exit = exit_fn
        self._dump = (
            dump_fn
            if dump_fn is not None
            else (lambda: faulthandler.dump_traceback(all_threads=True))
        )
        self._poll = poll_s if poll_s is not None else min(1.0, max(0.02, self.timeout_s / 4))
        self._thread = None
        self._lock = threading.Lock()

    def note(self, **entry) -> None:
        self.ring.append((time.monotonic(), entry))

    @contextlib.contextmanager
    def watch(self, site: str, **context):
        if self.rank is None:
            self.rank = mpi_rank()  # on the calling (executor) thread, never from the watchdog
        if self._thread is None:
            with self._lock:
                if self._thread is None:
                    self._thread = threading.Thread(
                        target=self._loop, name="kv-collective-watch", daemon=True
                    )
                    self._thread.start()
        previous = self.current
        self.current = (site, time.monotonic(), context)
        try:
            yield
        finally:
            self.current = previous

    def _loop(self) -> None:
        while not self.fired:
            time.sleep(self._poll)
            current = self.current
            if current is None:
                continue
            site, started, context = current
            waited = time.monotonic() - started
            if waited <= self.timeout_s:
                continue
            self.fired = True
            now = time.monotonic()
            logger.error(
                f"LOOKUP_COLLECTIVE_STUCK rank={self.rank} site={site} waited_s={waited:.1f} "
                f"timeout_s={self.timeout_s:g} context={context}"
            )
            for at, entry in list(self.ring):
                logger.error(
                    f"LOOKUP_COLLECTIVE_RING rank={self.rank} ago_s={now - at:.3f} {entry}"
                )
            for stream in (sys.stdout, sys.stderr):
                try:
                    stream.flush()
                except Exception:  # noqa: BLE001 - best effort before the dump
                    pass
            self._dump()
            self._exit(COLLECTIVE_STUCK_EXIT)


_COLLECTIVE_TIMEOUT_S = float(os.environ.get(COLLECTIVE_TIMEOUT_ENV, "0") or 0)
_COLLECTIVE_WATCH: Optional[_CollectiveWatch] = (
    _CollectiveWatch(_COLLECTIVE_TIMEOUT_S) if _COLLECTIVE_TIMEOUT_S > 0 else None
)


def collective_watch(site: str, **context):
    """`COLLECTIVE_TIMEOUT_ENV`: a context manager around one host collective (a no-op when off)."""
    watch = _COLLECTIVE_WATCH
    return contextlib.nullcontext() if watch is None else watch.watch(site, **context)


#: ``1`` (off by default), exact: the per-iteration connector metadata travels from the leader in the scheduler
#: metadata's own columnar wire format (its ``to_wire`` / ``from_wire``; the Mooncake store's packs every page into a
#: few arrays) instead of as pickled objects. The leader keeps a shallow copy of what it built, as
#: META_BCAST_KEEP_ROOT_ENV does; every other rank rebuilds an equal object. Metadata without ``to_wire`` travels as
#: before.
META_WIRE_ENV = "TRTLLM_KV_CONNECTOR_META_WIRE"
_META_WIRE = os.environ.get(META_WIRE_ENV, "0") == "1"


#: 0 (off, default), 1 (shadow) or 2 (on): the per-finished-request save flag (``request_finished``: does the request
#: have saves in flight) without its leader broadcast. Every rank already binds every metadata the leader builds, and a
#: metadata that knows which requests it saves (``saving_request_ids``) tells each rank whether a request has had any
#: save emitted since its state was created, which is the leader's answer (Mooncake: ``emitted_saves``). Each rank keeps
#: those request ids, drops one when the request finishes or is reset, and answers from them. 1: the broadcast stays and
#: decides; a rank whose own answer differs logs ``SAVE_FLAG_SHADOW_MISMATCH`` (a ``SAVE_FLAG_SHADOW`` line every
#: `SAVE_FLAG_REPORT_EVERY` finishes counts them). 2: no broadcast; the leader keeps its scheduler's answer, every other
#: rank its own. Only once a metadata of such a type was bound (the same on every rank); before, the broadcast stays.
LOCAL_SAVE_FLAG_ENV = "TRTLLM_KV_CONNECTOR_LOCAL_SAVE_FLAG"
_LOCAL_SAVE_FLAG = int(os.environ.get(LOCAL_SAVE_FLAG_ENV, "0") or 0)
SAVE_FLAG_REPORT_EVERY = 1000


def _note_saving_requests(manager, metadata) -> None:
    """`LOCAL_SAVE_FLAG_ENV`: remember the requests this bound metadata saves (every rank binds the same ones).

    A module function, not a method: tests drive the manager's methods unbound on stand-in managers."""
    if not _LOCAL_SAVE_FLAG:
        return
    saving = getattr(metadata, "saving_request_ids", None)
    if saving is None:
        return
    if getattr(manager, "_saving_ids", None) is None:
        manager._saving_ids = set()
    manager._saving_ids.update(saving())


def _save_flag_shadow(manager, req, leader: bool, local: bool) -> None:
    """`LOCAL_SAVE_FLAG_ENV` shadow: compare this rank's own save flag with the broadcast one."""
    counts = getattr(manager, "_save_flag_counts", None)
    if counts is None:
        counts = manager._save_flag_counts = [0, 0]
    counts[0] += 1
    if leader != local:
        counts[1] += 1
        logger.error(
            f"SAVE_FLAG_SHADOW_MISMATCH rank={mpi_rank()} request={req.request_id} leader={int(leader)} "
            f"local={int(local)}"
        )
    if counts[0] == 1 or counts[0] % SAVE_FLAG_REPORT_EVERY == 0 or leader != local:
        logger.info(
            f"SAVE_FLAG_SHADOW rank={mpi_rank()} compared={counts[0]} mismatches={counts[1]}"
        )


class _MetaWire:
    """`META_WIRE_ENV`: a metadata object's wire form on the way through the leader broadcast."""

    __slots__ = ("cls", "payload", "keep")

    def __init__(self, cls, payload, keep=None) -> None:
        self.cls, self.payload, self.keep = cls, payload, keep

    def __getstate__(self):
        return (self.cls, self.payload)  # never the leader's own object

    def __setstate__(self, state) -> None:
        self.cls, self.payload = state
        self.keep = None

    @staticmethod
    def wrap(metadata):
        to_wire = getattr(metadata, "to_wire", None)
        return metadata if to_wire is None else _MetaWire(type(metadata), to_wire(), keep=metadata)

    @staticmethod
    def unwrap(received):
        """The metadata: a shallow copy of the leader's own object on the leader, the decoded one elsewhere."""
        if not isinstance(received, _MetaWire):
            return received
        if received.keep is not None:
            return copy.copy(received.keep)
        return received.cls.from_wire(received.payload)


def collective_note(**entry) -> None:
    """`COLLECTIVE_TIMEOUT_ENV`: remember one lookup this rank entered (the stuck report lists the last ones)."""
    watch = _COLLECTIVE_WATCH
    if watch is not None:
        watch.note(**entry)


TRACE_RESERVES: List[int] = []
#: Ids per list (saving, loading) one rank reports per round; more are reported in later rounds (sorted, lowest first).
FINISHED_PIPELINE_CAPACITY = 1024
#: ``1`` (off by default), a gate for local lookup answers (a worker's ``local_lookup_answer``): the leader still
#: broadcasts each lookup's answer and the followers answer from it, as without local answers, but each follower also
#: derives its own and logs ``HOSTPATH_SHADOW_MISMATCH`` wherever the two differ. No effect without local answers.
HOSTPATH_SHADOW_ENV = "TRTLLM_HOSTPATH_SHADOW"
#: Package tag of the host-path changes in this file, printed once per rank (``HOSTPATH_PKG=...``) with the md5 of
#: this file and of the connector worker's module, so a job can check which overlay it runs. Printed only when one of
#: them is engaged (local lookup answers, the shadow gate, probe at enqueue, or from pae-v37 the KV knobs it reports:
#: native SWA priority, token delta, its shadow, page delta; from pae-v38 the collective guards: the collective
#: timeout and the lookup entry check): a stock run logs nothing new.
HOSTPATH_PKG = "pae-v38"
#: Lookups between two ``HOSTPATH_SHADOW`` count lines per rank.
HOSTPATH_SHADOW_REPORT_EVERY = 1000


def _file_md5(path: Optional[str]) -> str:
    """The first 8 hex digits of a file's md5, or ``?`` when it cannot be read."""
    if not path:
        return "?"
    try:
        with open(path, "rb") as handle:
            return hashlib.md5(handle.read(), usedforsecurity=False).hexdigest()[:8]
    except OSError:
        return "?"


class _FinishedRound:
    """One outstanding non-blocking allgather of (saving ids, loading ids) per rank.

    Used with TRTLLM_KV_CONNECTOR_FINISHED_PIPELINED.
    """

    def __init__(self, comm, capacity: int = FINISHED_PIPELINE_CAPACITY):
        import numpy as np

        self._np = np
        self._comm = comm
        self._cap = capacity
        self._words = 2 + 2 * capacity
        self._send = np.zeros(self._words, dtype=np.int64)
        self._recv = np.zeros((comm.Get_size(), self._words), dtype=np.int64)
        self._req = None
        self.rounds = 0
        self.skipped = 0

    @property
    def outstanding(self) -> bool:
        return self._req is not None

    def start(self, saving: Iterable[int], loading: Iterable[int]) -> None:
        assert self._req is None, "previous round not finished"
        saving = sorted(saving)[: self._cap]
        loading = sorted(loading)[: self._cap]
        for rid in saving + loading:
            if not 0 <= rid < 2**63:
                raise ValueError(f"{FINISHED_PIPELINED_ENV}: request id {rid} does not fit int64")
        buf = self._send
        buf[:] = 0
        buf[0], buf[1] = len(saving), len(loading)
        buf[2 : 2 + len(saving)] = saving
        buf[2 + self._cap : 2 + self._cap + len(loading)] = loading
        self._req = self._comm.Iallgather(buf, self._recv)
        self.rounds += 1

    def finish(self) -> Tuple[Set[int], Set[int]]:
        """Wait for the outstanding round; return the ids every rank reported (saving, loading)."""
        self._req.Wait()
        self._req = None
        rows = self._recv
        cap = self._cap
        saving = [set(int(x) for x in row[2 : 2 + int(row[0])]) for row in rows]
        loading = [set(int(x) for x in row[2 + cap : 2 + cap + int(row[1])]) for row in rows]
        return set.intersection(*saving), set.intersection(*loading)


def _broadcast_keep_root(obj, is_root: bool, root: int = 0):
    """`mpi_broadcast` of ``obj`` from ``root``, where the root does not unpickle its own payload.

    The root pickles ``obj`` once and broadcasts the bytes (one collective, as `mpi_broadcast`);
    every other rank unpickles them. ``obj`` is ignored on the other ranks. The root gets a
    shallow copy of ``obj``: a worker that rebinds the metadata's attributes (the Mooncake
    worker's ``_localize`` does) then never changes the object a scheduler keeps (for
    ``narrow_connector_meta``), as with a broadcast copy.
    """
    if global_mpi_size() <= 1:
        return obj
    if is_root:
        mpi_comm().bcast(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL), root)
        return copy.copy(obj)
    return pickle.loads(mpi_comm().bcast(None, root))  # nosec B301 - bytes from rank root


#: See `KvCacheConnectorWorker.get_allocation_fence`.
AllocationFence = Callable[[Iterable[int]], None]

#: See `KvCacheConnectorWorker.get_local_page_indices`.
LocalPageIndices = Callable[[int], List[List[int]]]

#: See `KvCacheConnectorWorker.get_local_page_lookup`: (request id, {layer group: block ordinals}, verify) ->
#: ({layer group: slots}, groups answered by the full query, groups that differed under verify).
LocalPageLookup = Callable[..., Tuple[Dict[int, object], int, int]]


def _is_dummy_request(request) -> bool:
    """Whether *request* is a padding request with no prompt of its own.

    Attention DP pads every rank's batch with dummies so the fleet steps in
    lockstep, and CUDA-graph warm-up uses them too. They own pages but no
    content, so a connector must neither look them up, save them nor pin them.
    """
    # Compared against True: a flag that is not a real bool (a mock, a binding
    # object) must not turn a real request into a dummy.
    return any(
        getattr(request, name, False) is True
        for name in ("is_attention_dp_dummy", "is_dummy_request", "is_cuda_graph_dummy")
    )


# Used to store data for a single inflight request.
@dataclass
class RequestData:
    # The request ID.
    request_id: int
    # The new tokens that were generated in the prior forward pass.
    new_tokens: List[int]
    # The new block IDs allocated in the prior forward pass.
    new_block_ids: List[int]
    # The position of the latest token with computed (valid) kv cache values.
    computed_position: int
    # The number of scheduled tokens for the upcoming forward pass.
    num_scheduled_tokens: int
    # The cumulative chain of block hashes for full blocks of beam 0. Each entry
    # is the hash that KV cache events will report for the corresponding block;
    # the chain is read directly from the KV cache manager's stored block hashes
    # rather than recomputed Python-side. May front-run the corresponding KV cache
    # event emission slightly: when a block becomes full during generation, its
    # hash is committed in the same scheduler step.
    block_hashes: List[int] = field(default_factory=list)
    # The retention priorities for each new block (same length as new_block_ids).
    # Used for priority-based offload filtering. None means use default priority.
    priorities: Optional[List[int]] = None
    # Per-request cache salt that the KV cache manager uses to isolate reuse
    # between requests carrying different salts. Connectors that key cached
    # content on token sequences (e.g. by hashing tokens to a file path or
    # remote object id) MUST mix cache_salt into their identifiers,
    # otherwise blocks from a different salt could be incorrectly reused.
    cache_salt: Optional[str] = None
    # New page slot indices per layer group, indexed by layer group id. A block
    # that is out of window, or has no page in that group, appears as
    # BAD_PAGE_INDEX in place, keeping ordinals aligned to token ranges. Empty
    # when block IDs are a single flat space, which `new_block_ids` describes.
    new_block_ids_by_layer_group: List[List[int]] = field(default_factory=list)
    # Every page slot index the request holds now, per layer group (KVCacheManagerV2 only; empty otherwise). The deltas
    # above never revise an ordinal they already reported, but a commit can move a block to another page
    # (`KvCache::_commitBlock` rebases a full block onto the radix tree's copy and releases the request's own page), so
    # a connector that addresses a block after its commit reads it from here.
    current_block_ids_by_layer_group: List[List[int]] = field(default_factory=list)


# A class to store some basic data regarding all inflight requests.
# This is used when calling `build_connector_meta` on the scheduler.
@dataclass
class SchedulerOutput:
    # Requests being scheduled for the first time. Requests will show up in `new_request` exactly once.
    new_requests: List[RequestData] = field(default_factory=list)

    # Requests being scheduled, that have already shown up in `new_requests`.
    cached_requests: List[RequestData] = field(default_factory=list)

    # Owner of the local block IDs under attention DP. None denotes the
    # shared-request tensor-parallel path. This is not a storage namespace.
    attention_dp_rank: int | None = None
    # Confirmed transfers, including loads whose requests are parked outside
    # the compute batch. A reservation ID identifies one destination allocation.
    prefix_loads: List["PrefixLoad"] = field(default_factory=list)


@dataclass(frozen=True)
class PrefixReservation:
    reservation_id: int
    request_id: int
    start: int
    end: int
    is_async: bool


@dataclass(frozen=True)
class PrefixLoad(PrefixReservation):
    block_ids_by_layer_group: List[List[int]]
    tokens: List[int]
    cache_salt: Optional[str]


def _flat_form_unavailable(flat: str, grouped: str) -> Callable:
    """A stand-in for ``flat`` that names the form this connector implements."""

    def unavailable(self, *args, **kwargs):
        raise NotImplementedError(
            f"{type(self).__name__} implements {grouped}, not {flat}. {flat} is "
            "what a cache that describes itself as one flat list calls, rather "
            "than one list per layer group; implement it too to run on such a "
            "model."
        )

    unavailable.__name__ = flat
    unavailable.__qualname__ = flat
    return unavailable


def _satisfy_flat_abstracts(cls: type, base: type, pairs: Dict[str, str]) -> None:
    """Let an override of the per-layer-group form stand in for the flat one.

    ``request_finished`` and ``request_finished_by_layer_group`` are two
    spellings of one callback, and a connector implements whichever one its
    cache reports in. Only the flat spelling is abstract, so without this a
    VSWA-only connector would not instantiate at all, and would have to carry a
    dead flat method purely to clear the abstract flag -- abstractness is
    tracked per method name, so overriding the per-group form does not clear it.

    Called from ``__init_subclass__``, which runs before ``ABCMeta`` collects
    ``__abstractmethods__``, so the injected method counts as an implementation.
    A connector that implements neither form is left alone and still fails at
    construction with a ``TypeError`` naming the flat method.
    """
    for flat, grouped in pairs.items():
        if getattr(cls, grouped, None) is getattr(base, grouped):
            # The per-layer-group form is the base default, so nothing stands in.
            continue
        if not getattr(getattr(cls, flat, None), "__isabstractmethod__", False):
            continue
        setattr(cls, flat, _flat_form_unavailable(flat, grouped))


class KvCacheConnectorWorker(ABC):
    #: Whether this worker runs owner-local under attention data parallelism:
    #: one worker per attention-DP rank moving only that rank's requests, with
    #: KV that every rank addresses the same way (each rank holds all KV heads
    #: of its own requests). See `KvCacheConnectorManager` (enable_attention_dp).
    supports_attention_dp: bool = False

    def __init__(self, llm_args: TorchLlmArgs):
        self._llm_args = llm_args
        self._metadata = None
        self._allocation_fence: Optional[AllocationFence] = None
        self._execution_stream: Optional[torch.cuda.Stream] = None
        self._local_page_indices: Optional[LocalPageIndices] = None
        super().__init__()

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _satisfy_flat_abstracts(
            cls,
            KvCacheConnectorWorker,
            {"register_kv_caches": "register_kv_cache_layout"},
        )

    @property
    def capacity_only(self) -> bool:
        """Whether this worker contributes resources but transfers no KV.

        Several executor guards exist to protect the page addresses a
        connector registers: the capacity scheduler is restricted, cache tiers
        below GPU are refused, and per-layer hooks are installed. A worker that
        registers nothing needs none of them, so overriding this leaves its
        engine alone. It still participates in construction and shutdown.

        Must answer the same on every rank. The ranks are gathered at startup
        and a deployment whose ranks disagree is rejected there.
        """
        return False

    def bind_connector_meta(self, metadata: object):
        self._metadata = metadata

    def get_connector_meta(self) -> object:
        return self._metadata

    def _clear_connector_meta(self):
        self._metadata = None

    def bind_allocation_fence(self, fence: Optional[AllocationFence]):
        self._allocation_fence = fence

    def get_allocation_fence(self) -> Optional[AllocationFence]:
        """A callable that blocks until the named requests' pages are free of earlier GPU work.

        A writer no CUDA stream orders, such as the NIC, must call it with the
        requests it is about to write into first.

        Returns:
            The fence, or None when the KV cache manager offers none.
        """
        return self._allocation_fence

    def bind_execution_stream(self, stream: Optional[torch.cuda.Stream]):
        self._execution_stream = stream

    def get_execution_stream(self) -> Optional[torch.cuda.Stream]:
        """The KV cache manager's execution stream, or None when it names none.

        Page reuse is ordered on this stream: a previous owner's queued work,
        and the connector side allocation stream once the batch is reported,
        are behind an event recorded on it. `start_load_kv` receives the
        executor's current stream, which joins this one only around forwards,
        so a writer on a stream of its own must order itself behind this one.
        """
        return self._execution_stream

    def bind_local_page_indices(self, resolver: Optional[LocalPageIndices]):
        self._local_page_indices = resolver

    def get_local_page_indices(self) -> Optional[LocalPageIndices]:
        """This rank's own page slots of a request, per layer group, by block ordinal.

        Connector metadata is built on rank 0 and broadcast, so the slot
        indices in it are rank 0's. Tensor-parallel ranks agree on which blocks
        a request holds but not always on their slots (the KV cache manager
        prefers a recycled slot whose last GPU use has finished, which depends
        on each rank's GPU progress). A worker that touches pages maps each
        block ordinal back through this before it reads or writes.

        Returns:
            A callable from request id to per-group slot lists (unmasked, so a
            block the window has passed still shows the slot attached to it),
            or None when the KV cache manager offers none.
        """
        return self._local_page_indices

    # Class default, so a worker built without __init__ (test doubles) reads None.
    _local_page_lookup: Optional[LocalPageLookup] = None

    def bind_local_page_lookup(self, lookup: Optional[LocalPageLookup]):
        self._local_page_lookup = lookup

    def get_local_page_lookup(self) -> Optional[LocalPageLookup]:
        """This rank's own page slots of a request at just the given block ordinals.

        The same answer as `get_local_page_indices` for those ordinals, without
        building the request's whole table (see
        `KVCacheManagerV2.lookup_local_page_indices_for_id`). None when the KV
        cache manager offers none; a worker then uses `get_local_page_indices`.
        """
        return self._local_page_lookup

    def register_forward_pass_callable(self) -> Callable:
        """
        This callable will be called at the end of the forward pass.

        Any CUDA calls which happen in the callable will execute on the
        same stream as the forward pass.

        This method is typically used by the connector to insert a
        cuda event into the forward pass cuda stream to obtain a
        signal of when it's appropriate to start offloading cache blocks.
        """

    @abstractmethod
    def register_kv_caches(self, kv_cache_tensor: torch.Tensor):
        """
        Register the KV cache tensors to the worker.
        This can be used for something like NIXL registration.

        Args:
            kv_cache_tensor: The contiguous KV cache tensor.
        """

    def register_kv_cache_layout(self, layout: "KvCacheLayout") -> None:
        """
        Register the KV cache pools described by ``layout``.

        Called instead of ``register_kv_caches`` when the cache has one slot
        address space per pool and one page-index space per layer group, which
        a single tensor cannot always describe. The bytes for page slot ``i`` of a
        region live at ``region.base + region.stride * i`` for ``region.size``
        bytes, or equivalently at ``region.as_tensor()[i]``; the page indices in
        ``RequestData.new_block_ids_by_layer_group[g]`` are scoped to layer
        group ``g`` and index that group's regions. With a single layer group
        they are also reported flat, in ``RequestData.new_block_ids``.

        Args:
            layout: Description of the KV cache pools; see ``KvCacheLayout``.

        The default forwards a single-pool cache to ``register_kv_caches`` with
        the tensor shape that path has always received, so a connector that does
        not override this keeps working wherever one tensor describes the cache.
        Override it for several layer groups (variable sliding-window
        attention), several regions (block scales, or layers of differing size),
        or to address regions directly.
        """
        tensor = layout.as_single_pool_tensor()
        if tensor is None:
            raise NotImplementedError(
                f"{type(self).__name__} does not implement "
                "register_kv_cache_layout, and this KV cache cannot be described "
                f"as one pool tensor: {len(layout.groups)} layer group(s), "
                f"{sum(len(group.regions) for group in layout.groups)} region(s). "
                "Implement register_kv_cache_layout to address the regions directly."
            )
        self.register_kv_caches(tensor)

    @abstractmethod
    def start_load_kv(self, stream: torch.cuda.Stream):
        """
        Begin loading the KV cache in preparation for the next forward pass.
        Specific blocks to transfer are indicated by the scheduler's metadata.
        """

    @abstractmethod
    def wait_for_layer_load(self, layer_idx: int, stream: torch.cuda.Stream):
        """
        Wait for a layer to finish being loaded before proceeding with the forward pass on the layer.
        Note: This function is called immediately before the layer's work is enqueued into the stream.

        Args:
            layer_idx: The index of the layer to wait for.
            stream: The stream the forward pass is being executed on.
        """

    @abstractmethod
    def save_kv_layer(self, layer_idx: int, stream: torch.cuda.Stream):
        """
        Begin saving the KV cache for a layer.
        Note: This function is called immediately after the layer's work is enqueued into the stream.

        Args:
            layer_idx: The index of the layer to save.
            stream: The stream the forward pass is being executed on.
        """

    @abstractmethod
    def wait_for_save(self, stream: torch.cuda.Stream):
        """
        Block until all synchronous saving operations are complete. Called at the end of the forward pass.
        """

    @abstractmethod
    def get_finished(
        self, finished_gen_req_ids: List[int], started_loading_req_ids: List[int]
    ) -> Tuple[List[int], List[int]]:
        """
        Get the requests that have finished loading and saving.

        Args:
            finished_gen_req_ids: The IDs of the requests that have
                finished generating tokens, and are now asynchronously saving.
            started_loading_req_ids: The IDs of the requests that have
                started asynchronously loading.

        Returns:
            The IDs of the requests that have finished saving.
            The IDs of the requests that have finished loading.

        Note: IDs may only be returned from this call after they've been
        provided in the ``finished_gen_req_ids`` and
        ``started_loading_req_ids`` arguments.  Additionally, the runtime
        will only take action based on these returned IDs once they've
        been returned by all workers holding the request's attention shards.
        With attention DP each request has one local worker; unrelated DP
        owners do not participate in its completion.
        """

    def get_finished_prefix_loads(self) -> List[int]:
        """Return reservation IDs whose confirmed writes have finished locally.

        Implement together with the scheduler's reservation methods. Report
        both synchronous and asynchronous loads, using the IDs received through
        ``SchedulerOutput.prefix_loads``. Do not wait for other workers. The
        runtime retains allocations until an ordered retirement decision arrives.
        """
        return []

    def shutdown(self) -> None:
        """Release whatever this worker holds, once the executor is done with it.

        Called once, after the executor's worker thread has joined, so no
        transfer can start afterwards. Implementations must be idempotent.
        """


class KvCacheConnectorScheduler(ABC):
    #: Whether this scheduler can run once per attention-DP rank, deciding only
    #: for the requests that rank owns. See `KvCacheConnectorWorker`.
    supports_attention_dp: bool = False

    def __init__(self, llm_args: TorchLlmArgs):
        self._llm_args = llm_args
        super().__init__()

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _satisfy_flat_abstracts(
            cls,
            KvCacheConnectorScheduler,
            {
                "request_finished": "request_finished_by_layer_group",
                "update_state_after_alloc": "update_state_after_alloc_by_layer_group",
            },
        )

    @abstractmethod
    def build_connector_meta(self, scheduler_output: SchedulerOutput):
        """
        Build the metadata for the worker.
        This is called by the KV Cache Manager when adding a sequence.
        Args:
            scheduler_output: The data for all inflight requests.

        Returns:
            The metadata for the workers.
        """

    @abstractmethod
    def get_num_new_matched_tokens(
        self, request: LlmRequest, num_computed_tokens: int
    ) -> Tuple[int, bool]:
        """
        Get the number of tokens that can be loaded from remote KV cache.
        This does not include the tokens already matched on device (indicated by `num_computed_tokens`).

        Args:
            request: The request to get the number of tokens for.
            num_computed_tokens: The number of tokens already matched on device.

        Returns:
            The number of tokens that can be loaded from remote KV cache.
            Whether the tokens will be loaded asynchronously.
        """

    def probe_num_matched_tokens(
        self, request: LlmRequest, num_computed_tokens: int
    ) -> Optional[int]:
        """Estimate what ``get_num_new_matched_tokens`` would offer, without its effects.

        Ranks queued context requests, so it may run long before the request's
        query or for a request that is never queried. It must not start a
        transfer, record an offer, or change what a later query answers.

        Returns:
            Tokens beyond ``num_computed_tokens`` the connector could supply now,
            or None when it cannot tell without querying.
        """
        return None

    def reserve_prefix(
        self, request: LlmRequest, num_computed_tokens: int, reservation_id: int
    ) -> Tuple[int, bool]:
        """Protect an additional prefix without starting a transfer.

        The returned count defines ``[num_computed_tokens, start + count)``.
        Keep that content immutable and available until its exact range is
        released. Loads start only from confirmed ``prefix_loads`` metadata;
        the runtime may release all or part of this promise before admission.
        """
        raise NotImplementedError

    def release_prefix_reservation(
        self, request: LlmRequest, reservation_id: int, start: int, end: int
    ) -> None:
        """Release protection for a half-open range of a reservation.

        The range is either unused or complete on every worker. This callback
        never aborts transmission, and overlapping reservations retain their
        own protection until each is released.
        """
        raise NotImplementedError

    @abstractmethod
    def request_finished(self, request: LlmRequest, cache_block_ids: List[int]) -> bool:
        """
        Called when a request is finished generating tokens.

        Args:
            request: The request that finished generating tokens.
            cache_block_ids: Page slot indices to save from. Under a sliding
                window this covers the live window only -- blocks the window
                has passed hold no readable KV and appear as ``-1``.

        Returns:
            Whether the request is performing asynchronous saving operations.
            If true, this indicates that the kv cache manager should wait
            to deallocate the blocks until the saving has completed
            (determined by ``get_finished`` on the workers).
        """

    def request_finished_by_layer_group(
        self, request: LlmRequest, cache_block_ids_by_layer_group: List[List[int]]
    ) -> bool:
        """
        Per-layer-group form of ``request_finished``.

        Called instead of the flat form when the KV cache has more than one
        layer group. Same return contract as ``request_finished``. Implement it
        together with ``update_state_after_alloc_by_layer_group``; a connector
        missing either one is rejected during executor bring-up for such a
        model.

        Args:
            request: The request that finished generating tokens.
            cache_block_ids_by_layer_group: Page slot indices per layer group,
                indexed by layer group id, with ``-1`` where a block has no page
                in that group.
        """
        if len(cache_block_ids_by_layer_group) != 1:
            raise NotImplementedError(
                f"{type(self).__name__} does not implement "
                "request_finished_by_layer_group, and this KV cache has "
                f"{len(cache_block_ids_by_layer_group)} layer groups, whose page "
                "indices cannot share one list."
            )
        return self.request_finished(request, cache_block_ids_by_layer_group[0])

    def request_reset(self, request: LlmRequest) -> None:
        """
        Called when a request's allocation is released for it to run again.

        Rollback and failed admission take this path, where request_finished
        ends a request instead. Another request may own the released pages
        before this one is readmitted, so state the connector recorded in page
        indices has to be dropped or rebuilt here. Defaults to a no-op.

        Args:
            request: The request whose allocation was released.
        """

    @abstractmethod
    def update_state_after_alloc(self, request: LlmRequest, block_ids: List[int]):
        """
        Called after get_num_new_matched_tokens is called to provide the block ids to the scheduler.

        Args:
            request: The request that was allocated resources.
            block_ids: The KV cacheblock IDs that were allocated.
        """

    def update_state_after_alloc_by_layer_group(
        self, request: LlmRequest, block_ids_by_layer_group: List[List[int]]
    ) -> None:
        """
        Per-layer-group form of ``update_state_after_alloc``.

        Called instead of the flat form when the KV cache has more than one
        layer group, where a single list cannot describe the allocation: a page
        index is scoped to a group, so indices from different groups collide.
        Implementing this is what makes a connector usable under variable
        sliding-window attention; a connector that implements only the flat form
        is rejected during executor bring-up for such a model.

        Args:
            request: The request that was allocated resources.
            block_ids_by_layer_group: Page slot indices per layer group, indexed
                by layer group id. Entry ``[g][i]`` describes block ordinal
                ``i`` of group ``g``, and is ``-1`` (``BAD_PAGE_INDEX``) where
                that block has no page in that group.
        """
        if len(block_ids_by_layer_group) != 1:
            raise NotImplementedError(
                f"{type(self).__name__} does not implement "
                "update_state_after_alloc_by_layer_group, and this KV cache has "
                f"{len(block_ids_by_layer_group)} layer groups, whose page indices "
                "cannot share one list."
            )
        self.update_state_after_alloc(request, block_ids_by_layer_group[0])

    def wait_for_initialization(self):
        """
        Some connectors need to wait for some resources to be initialized.
        For example, FlexKV needs to wait for the FlexKV manager to be initialized.
        """
        return


# An internal dataclass to handle async saving/loading requests.
@dataclass
class AsyncRequests:
    saving: Dict[int, LlmRequest]
    loading: Dict[int, LlmRequest]

    def add_from(self, other: "AsyncRequests"):
        """
        Remove requests from the other `AsyncRequests` object, and add them to this one.
        """
        self.saving.update(other.saving)
        self.loading.update(other.loading)

        other.saving = dict()
        other.loading = dict()

    def extract_by_id(self, saving_ids: List[int], loading_ids: List[int]) -> "AsyncRequests":
        """
        Extract the requests with the given IDs from this `AsyncRequests` object.

        Args:
            saving_ids: The IDs of the requests to extract.
            loading_ids: The IDs of the requests to extract.
        """
        new_async_requests = AsyncRequests(dict(), dict())

        for req_id in saving_ids:
            new_async_requests.saving[req_id] = self.saving[req_id]
            del self.saving[req_id]
        for req_id in loading_ids:
            new_async_requests.loading[req_id] = self.loading[req_id]
            del self.loading[req_id]

        return new_async_requests

    @property
    def saving_ids(self) -> Set[int]:
        """
        Get the IDs of the requests that are being saved asynchronously.
        """
        return set(self.saving.keys())

    @property
    def loading_ids(self) -> Set[int]:
        """
        Get the IDs of the requests that are being loaded asynchronously.
        """
        return set(self.loading.keys())


#: Opt-in (default off): report a context request's tokens to the connector without re-reading its whole prompt
#: on every chunk; see KvCacheConnectorSchedulerOutputRequest.update_and_build_data.
TOKEN_DELTA_ENV = "TRTLLM_KV_CONNECTOR_TOKEN_DELTA"  # nosec B105
_TOKEN_DELTA = os.environ.get(TOKEN_DELTA_ENV, "0") == "1"


#: Opt-in (default off), exact: a context request's prompt tokens reach the connector scheduler as a read-only view of
#: the executor's int32 prompt array (``py_prompt_tokens_i32``, kept by TRTLLM_CTX_TOKEN_ARRAY with
#: TRTLLM_MOONCAKE_STORE_HASH_FROM_ARRAY) instead of ``get_tokens(0)`` converted to a Python list and copied twice more
#: (slice, extend). When every context request is one chunk, build_scheduler_output materializes every new
#: prompt (~100k tokens) as Python ints each step. Used only for a CONTEXT_INIT request whose array still holds every
#: token of the request, and only when this rank's connector scheduler declares ``accepts_prompt_token_views`` (the
#: Mooncake store's) or the rank has none (followers never read the tokens). ``list(view)`` is the list it replaces,
#: element for element, and a view pickles as that list. A TOKEN_ARRAY line (first view, every TOKEN_ARRAY_REPORT_EVERY
#: reports) counts views and fallbacks per process.
TOKEN_ARRAY_ENV = "TRTLLM_KV_CONNECTOR_TOKEN_ARRAY"  # nosec B105
_TOKEN_ARRAY = os.environ.get(TOKEN_ARRAY_ENV, "0") == "1"
TOKEN_ARRAY_REPORT_EVERY = 1000
_TOKEN_ARRAY_COUNTS = [0, 0]  # reports served from a view, reports that fell back to the list


class PromptTokenView:
    """TOKEN_ARRAY_ENV: tokens ``[start, end)`` of a request's int32 prompt array.

    Read-only; elements are Python ints.
    """

    __slots__ = ("array", "start", "end")

    def __init__(self, array, start: int, end: int) -> None:
        if not 0 <= start <= end <= len(array):
            raise ValueError(f"PromptTokenView [{start}, {end}) outside a {len(array)}-token array")
        self.array, self.start, self.end = array, int(start), int(end)

    def __len__(self) -> int:
        return self.end - self.start

    def __getitem__(self, index):
        if isinstance(index, slice):
            return self.tolist()[index]
        n = self.end - self.start
        if index < 0:
            index += n
        if not 0 <= index < n:
            raise IndexError("PromptTokenView index out of range")
        return int(self.array[self.start + index])

    def __iter__(self):
        return iter(self.tolist())

    def __bool__(self) -> bool:
        return self.end > self.start

    def tolist(self) -> List[int]:
        return self.array[self.start : self.end].tolist()

    def __eq__(self, other) -> bool:
        if isinstance(other, PromptTokenView):
            other = other.tolist()
        try:
            return self.tolist() == list(other)
        except TypeError:
            return NotImplemented

    def __ne__(self, other) -> bool:
        equal = self.__eq__(other)
        return equal if equal is NotImplemented else not equal

    __hash__ = None

    def __reduce__(self):
        return (list, (self.tolist(),))  # crosses a process boundary as the list it stands for

    def __repr__(self) -> str:
        return f"PromptTokenView([{self.start}, {self.end}) of {len(self.array)})"


def _prompt_token_view(req: LlmRequest) -> Optional[PromptTokenView]:
    """TOKEN_ARRAY_ENV: the whole prompt as a view when the request is a context request whose int32 prompt array still
    holds every token (nothing generated or appended), else None (the list path)."""
    array = getattr(req, "py_prompt_tokens_i32", None)
    if array is None or req.state != LlmRequestState.CONTEXT_INIT:
        return None
    if len(array) != int(req.get_num_tokens(0)):
        return None
    return PromptTokenView(array, 0, len(array))


def _token_array_count(view: bool) -> None:
    counts = _TOKEN_ARRAY_COUNTS
    counts[0 if view else 1] += 1
    total = counts[0] + counts[1]
    if (view and counts[0] == 1) or total % TOKEN_ARRAY_REPORT_EVERY == 0:
        logger.info(f"TOKEN_ARRAY views={counts[0]} fallbacks={counts[1]} pid={os.getpid()}")


def _page_delta_mode() -> int:
    """`kv_cache_manager_v2.PAGE_DELTA_ENV` (read there, so one knob drives the manager and this report)."""
    from ..kv_cache import kv_cache_manager_v2

    return kv_cache_manager_v2._PAGE_DELTA_MODE


class KvCacheConnectorSchedulerOutputRequest:
    def __init__(self):
        self.block_ids = []
        self.block_ids_by_layer_group: List[List[int]] = []
        # The tokens reported so far: a list, or (TOKEN_ARRAY_ENV) a PromptTokenView of the prompt array.
        self.tokens = []
        # TOKEN_ARRAY_ENV, set by the output manager for the requests it creates.
        self.prompt_token_views = False

    def update_and_build_data(self, req: LlmRequest, kv_cache_manager: "KVCacheManager"):
        from ..kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

        is_v2 = isinstance(kv_cache_manager, KVCacheManagerV2)
        # TOKEN_ARRAY_ENV: the prompt as a view of the executor's int32 array, no Python list (None: the list path).
        view = _prompt_token_view(req) if self.prompt_token_views else None
        if self.prompt_token_views:
            _token_array_count(view is not None)
        if view is None and isinstance(self.tokens, PromptTokenView):
            self.tokens = (
                self.tokens.tolist()
            )  # leaving the array path: the reported tokens become a list again
        # Opt-in (TOKEN_DELTA_ENV): a context request's prompt does not change while it is prefilled, so once
        # every token has been reported, later chunks skip converting the whole prompt to a Python list (an
        # O(prompt) copy per request per step, the bulk of build_scheduler_output on long prompts). Same output.
        num_tokens = req.get_num_tokens(0) if _TOKEN_DELTA else -1
        if (
            num_tokens >= 0
            and num_tokens == len(self.tokens)
            and req.state == LlmRequestState.CONTEXT_INIT
        ):
            tokens = None
            logger.info_once(
                f"KV connector: {TOKEN_DELTA_ENV}=1, context chunks after the first report no new prompt tokens "
                "without re-reading the prompt",
                key="kv_connector_token_delta",
            )
        elif view is not None:
            tokens = view
            num_tokens = len(view)
        else:
            tokens = req.get_tokens(0)
            num_tokens = len(tokens)

        new_block_ids_by_layer_group: List[List[int]] = []
        current_block_ids_by_layer_group: List[List[int]] = []
        if is_v2:
            # Block hashes and retention priorities have no V2 accessor yet, so
            # they are reported empty rather than guessed at.
            block_hashes = []
            if _page_delta_mode() and hasattr(
                kv_cache_manager, "get_page_indices_by_layer_group_from"
            ):
                # PAGE_DELTA_ENV: only the ordinals not reported yet, read from the published rows (same lists).
                suffixes = kv_cache_manager.get_page_indices_by_layer_group_from(
                    req, [len(seen) for seen in self.block_ids_by_layer_group]
                )
                while len(self.block_ids_by_layer_group) < len(suffixes):
                    self.block_ids_by_layer_group.append([])
                for layer_group_id, new_ids in enumerate(suffixes):
                    self.block_ids_by_layer_group[layer_group_id].extend(new_ids)
                    new_block_ids_by_layer_group.append(new_ids)
                current_block_ids_by_layer_group = [
                    list(seen) for seen in self.block_ids_by_layer_group
                ]
            else:
                indices_by_group = kv_cache_manager.get_page_indices_by_layer_group(req)
                current_block_ids_by_layer_group = indices_by_group
                while len(self.block_ids_by_layer_group) < len(indices_by_group):
                    self.block_ids_by_layer_group.append([])
                for layer_group_id, indices in enumerate(indices_by_group):
                    seen = self.block_ids_by_layer_group[layer_group_id]
                    new_ids = indices[len(seen) :]
                    seen.extend(new_ids)
                    new_block_ids_by_layer_group.append(new_ids)
            # A page index is scoped to a layer group, so several groups cannot
            # be flattened into `new_block_ids`; with one group -- every
            # non-VSWA, non-hybrid model -- that group's indices are the flat
            # list, and with several the by-group field is the only source.
            new_block_ids = (
                new_block_ids_by_layer_group[0] if len(new_block_ids_by_layer_group) == 1 else []
            )
            self.block_ids.extend(new_block_ids)
        else:
            block_ids = kv_cache_manager.get_cache_indices(req)

            # Commit hashes for any blocks that have become full since the last call
            # and read back the full cumulative chain. The C++ side sets each block's
            # mBlockKey/mHash on first call, so subsequent calls become pure lookups.
            block_hashes = kv_cache_manager.commit_and_get_block_hashes(req)

            new_block_ids = block_ids[len(self.block_ids) :]
            self.block_ids.extend(new_block_ids)

        if isinstance(tokens, PromptTokenView):
            # The same tokens[len(reported):] and reported + those, as views of the one array.
            new_tokens = PromptTokenView(tokens.array, len(self.tokens), tokens.end)
            self.tokens = PromptTokenView(tokens.array, 0, tokens.end)
        else:
            new_tokens = [] if tokens is None else tokens[len(self.tokens) :]
            if new_tokens:
                if isinstance(self.tokens, PromptTokenView):
                    self.tokens = self.tokens.tolist()
                self.tokens.extend(new_tokens)

        if req.state in (
            LlmRequestState.CONTEXT_INIT,
            LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS,
        ):
            computed_position = req.context_current_position
            num_scheduled_tokens = min(req.context_remaining_length, req.context_chunk_size)
        else:
            computed_position = num_tokens - 1
            num_scheduled_tokens = 1 + get_draft_token_length(
                req
            )  # Specdec with draft tokens is not supported yet.

        # Get retention priority for each new block only if retention config is
        # provided (for priority-based offload filtering). Priorities stay None
        # under KVCacheManagerV2, which honours no `KvCacheRetentionConfig`:
        # every page carries the default there, so reporting a priority would
        # misdescribe what the user asked for. Warn rather than report nothing
        # in silence -- the user configured retention and it is not in effect.
        priorities = None
        if req.kv_cache_retention_config is not None:
            if is_v2:
                logger.warning_once(
                    "KvCacheRetentionConfig has no effect in this configuration: no "
                    "per-block retention priority is honoured, so RequestData.priorities is "
                    "reported as None and a connector cannot filter offloads by priority. Set "
                    "kv_cache_config.use_kv_cache_manager_v2=False to keep retention "
                    "priorities on the connector path.",
                    key=V2_RETENTION_IGNORED_LOG_KEY,
                )
            else:
                priorities = [
                    kv_cache_manager.get_priority_by_block_id(block_id)
                    for block_id in new_block_ids
                ]

        return RequestData(
            req.request_id,
            new_tokens,
            new_block_ids,
            computed_position,
            num_scheduled_tokens,
            block_hashes=block_hashes,
            priorities=priorities,
            cache_salt=req.cache_salt,
            new_block_ids_by_layer_group=new_block_ids_by_layer_group,
            current_block_ids_by_layer_group=current_block_ids_by_layer_group,
        )


class KvCacheConnectorSchedulerOutputManager:
    def __init__(self, *, enable_attention_dp: bool = False, context_only: bool = False) -> None:
        self.enable_attention_dp = enable_attention_dp
        self.context_only = context_only
        self.requests = defaultdict(self._new_request)
        # TOKEN_ARRAY_ENV: report context prompts as views of the int32 prompt array (set by the connector manager).
        self.prompt_token_views = False
        self.external_loads = dict()

    def build_scheduler_output(
        self,
        scheduled_batch: ScheduledRequests,
        new_async_requests: AsyncRequests,
        kv_cache_manager: "KVCacheManager",
    ) -> SchedulerOutput:
        scheduler_output = SchedulerOutput()

        for req in scheduled_batch.context_requests:
            if self.enable_attention_dp and req.is_dummy_request:
                continue
            if req.request_id in new_async_requests.loading_ids:
                continue
            if _is_dummy_request(req):
                continue

            is_new = req.request_id not in self.requests

            request_data = self.requests[req.request_id].update_and_build_data(
                req, kv_cache_manager
            )

            # Don't include the connector matched tokens in the initial scheduler output.
            if req.request_id in self.external_loads:
                request_data.computed_position -= self.external_loads[req.request_id]

            if is_new:
                scheduler_output.new_requests.append(request_data)
            else:
                scheduler_output.cached_requests.append(request_data)

        for req in scheduled_batch.generation_requests:
            if _is_dummy_request(req):
                continue
            if self.context_only:
                if os.environ.get(CONTEXT_ONLY_AGG_ENV) == "1":
                    # Test/bring-up mode on an aggregated server: the connector
                    # serves and saves prompt KV only. A generation step is not
                    # reported, so rejected drafts never shrink a page list it
                    # tracks.
                    continue
                raise RuntimeError(
                    f"KV connector is configured context_only, but generation request "
                    f"{req.request_id} reached it. Only a disaggregated context server, "
                    "which never runs a generation step, may declare context_only."
                )
            request_data = self.requests[req.request_id].update_and_build_data(
                req, kv_cache_manager
            )

            scheduler_output.cached_requests.append(request_data)

        self.external_loads = dict()

        return scheduler_output

    def record_new_matched_tokens(self, request: LlmRequest, num_new_matched_tokens: int):
        self.external_loads[request.request_id] = num_new_matched_tokens

    def _new_request(self) -> KvCacheConnectorSchedulerOutputRequest:
        request = KvCacheConnectorSchedulerOutputRequest()
        request.prompt_token_views = self.prompt_token_views
        return request

    def reset_request(self, request_id: int) -> None:
        """Drop the per-request deltas so a replay is reported as a new request.

        ``block_ids`` and ``tokens`` are cumulative, so every
        ``update_and_build_data`` reports only what was appended since the last
        call. Once an allocation is destroyed that delta is taken against pages
        that no longer exist, and the replay lands in ``cached_requests``, which
        a connector that walks only ``new_requests`` never reads.
        """
        self.requests.pop(request_id, None)
        self.external_loads.pop(request_id, None)


class KvCacheConnectorManager(KvCacheConnectorManagerCpp):
    """
    The KvCacheConnectorManager is used to manager connector-related state.

    It has the following responsibilities:
    1. Managing the state of async requests (both offload and onboard)
    2. Handling MPI communication for tensor parallelism. Under attention DP,
       each rank runs its own scheduler adapter and worker without connector
       collectives. Adapters can use a shared external storage pool.

    Note: This class is solely an implementation detail, and is not part of the connector interface itself.
    When implementing a connector API, you do not need to implement this class.
    """

    def __init__(
        self,
        worker: KvCacheConnectorWorker,
        scheduler: Optional[KvCacheConnectorScheduler],
        *,
        enable_attention_dp: bool = False,
        context_only: bool = False,
    ):
        """
        Args:
            worker: This rank's connector worker.
            scheduler: The connector scheduler: on rank 0 only under tensor
                parallelism, on every rank under attention data parallelism.
            enable_attention_dp: Run owner-local. Each attention-DP rank
                schedules its own requests, so every rank has its own scheduler
                and every decision -- lookups, reservations, saves, completion
                -- is local to the rank that owns the request. No connector
                call is broadcast or gathered across ranks on the request path:
                the ranks call the connector for different requests, in
                different orders and counts, so a collective would pair
                unrelated calls. Both connector classes must declare
                ``supports_attention_dp``.
            context_only: The connector serves a disaggregated context server only (it never
                sees a generation step); see the generation-request check in `update_and_build_data`.
        """
        assert (scheduler is not None) == (enable_attention_dp or mpi_rank() == 0), (
            "A scheduler is required on every attention-DP owner, or only rank 0 for TP."
        )
        if enable_attention_dp:
            self.validate_attention_dp(type(worker), type(scheduler))

        super().__init__()

        self.worker = worker
        self.scheduler = scheduler
        #: Owner-local mode; see the constructor.
        self.enable_attention_dp = bool(enable_attention_dp)
        #: Whether the attached connector moves KV at all; see
        #: `KvCacheConnectorWorker.capacity_only`. Compared against True
        #: because this disables most of the per-request path, which is too
        #: much to infer from a merely truthy value.
        self.capacity_only = worker.capacity_only is True
        #: Declared by a disaggregated context server; see
        #: `KvCacheConnectorConfig.context_only`.
        self.context_only = context_only

        # Requests that haven't yet been passed into get_finished.
        self.new_async_requests = AsyncRequests(dict(), dict())

        # Requests that have been passed into get_finished, but haven't yet been returned.
        self.pending_async_requests = AsyncRequests(dict(), dict())

        # Requests that have been returned from get_finished locally, but haven't yet been returned by all workers.
        self.local_finished_async_requests = AsyncRequests(dict(), dict())

        # Requests that have finished loading asynchronously.
        self.finished_async_loading_requests = dict()

        # TRTLLM_KV_CONNECTOR_FINISHED_PIPELINED (off by default): see FINISHED_PIPELINED_ENV.
        self._finished_round: Optional[_FinishedRound] = None
        if os.environ.get(FINISHED_PIPELINED_ENV, "0") == "1" and not self.capacity_only:
            if enable_attention_dp:
                logger.warning(
                    f"{FINISHED_PIPELINED_ENV}=1 ignored: attention DP has no get_finished allgather"
                )
            elif mpi_world_size() > 1:
                self._finished_round = _FinishedRound(mpi_comm().Dup())
                logger.info(
                    f"[KV_CONNECTOR_FINISHED_PIPELINED] engaged on rank {mpi_rank()} (world {mpi_world_size()}): "
                    "get_finished agrees through a pipelined non-blocking round; idle rounds are skipped"
                )

        self._scheduler_output = None
        self._allocation_fence: Optional[AllocationFence] = None
        self._execution_stream: Optional[torch.cuda.Stream] = None
        self._local_page_indices: Optional[LocalPageIndices] = None
        self._local_page_lookup: Optional[LocalPageLookup] = None
        # See META_BCAST_KEEP_ROOT_ENV (off by default).
        self._meta_bcast_keep_root = os.environ.get(META_BCAST_KEEP_ROOT_ENV, "0") == "1"
        if self._meta_bcast_keep_root:
            logger.warning(
                f"KV connector rank {mpi_rank()}: metadata broadcast keeps the leader's object "
                f"({META_BCAST_KEEP_ROOT_ENV}=1)"
            )
        # See HOSTPATH_SHADOW_ENV (off by default) and `_run_lookup_on_leader`.
        self._hostpath_shadow = os.environ.get(HOSTPATH_SHADOW_ENV, "0") == "1"
        self._lookup_shadow_counts = [0, 0]  # lookups compared, mismatches
        worker_module = sys.modules.get(type(worker).__module__)
        native_prio = int(os.environ.get("TRTLLM_KV_NATIVE_SWA_PRIORITY", "0") == "1")
        kv_knobs = f"token_delta={int(_TOKEN_DELTA)} page_delta={_page_delta_mode()}"
        entry_check = int(os.environ.get("TRTLLM_MOONCAKE_STORE_LOOKUP_ENTRY_CHECK", "0") == "1")
        guards = (
            f"coll_timeout_s={_COLLECTIVE_TIMEOUT_S:g} entry_check={entry_check} meta_wire={int(_META_WIRE)} "
            f"save_flag={_LOCAL_SAVE_FLAG}"
        )
        if (
            self._lookup_answer_is_local()
            or self._hostpath_shadow
            or self._probe_at_enqueue()
            or native_prio
            or kv_knobs != "token_delta=0 page_delta=0"
            or guards != "coll_timeout_s=0 entry_check=0 meta_wire=0 save_flag=0"
        ):
            k_valid = (
                int(getattr(worker, "probe_at_enqueue_k_valid", 0) or 0)
                if self._probe_at_enqueue()
                else 0
            )
            # The v3.2 / v3.3 knobs (``probe_start= key_budget= switch_us= max_chains= one_round= rewind=``, zeros when
            # not armed), last.
            settings = getattr(worker, "probe_at_enqueue_settings", None)
            if not isinstance(settings, str) or not self._probe_at_enqueue():
                settings = (
                    "probe_start=0 key_budget=0 switch_us=0 max_chains=0 one_round=0 rewind=0"
                )
            logger.warning(
                f"HOSTPATH_PKG={HOSTPATH_PKG} rank={mpi_rank()} conn_md5={_file_md5(__file__)} "
                f"worker_md5={_file_md5(getattr(worker_module, '__file__', None))} "
                f"local_lookup_answer={int(self._lookup_answer_is_local())} shadow={int(self._hostpath_shadow)} "
                f"probe_at_enqueue={int(self._probe_at_enqueue())} k_valid={k_valid} {settings} "
                f"fast_parse={int(getattr(worker, 'probe_fast_parse', False) is True)} "
                f"gc_nvtx={int(getattr(worker, 'gc_nvtx', False) is True)} "
                f"range_cpu={int(getattr(worker, 'range_cpu', False) is True)} "
                f"load_vec={int(getattr(worker, 'load_vec', False) is True)} "
                # The KV manager's TRTLLM_KV_NATIVE_SWA_PRIORITY (the same environment on every rank), then (pae-v37)
                # TOKEN_DELTA_ENV and the KV manager's TRTLLM_KV_CONNECTOR_PAGE_DELTA mode, then
                # (pae-v38) COLLECTIVE_TIMEOUT_ENV, the worker's TRTLLM_MOONCAKE_STORE_LOOKUP_ENTRY_CHECK and
                # META_WIRE_ENV.
                f"native_prio={native_prio} {kv_knobs} {guards}"
            )
        self.scheduler_output_manager = KvCacheConnectorSchedulerOutputManager(
            enable_attention_dp=enable_attention_dp, context_only=context_only
        )
        # TOKEN_ARRAY_ENV: only for a scheduler that takes views (the Mooncake store's), or none (a follower never reads
        # the tokens it reports).
        if _TOKEN_ARRAY:
            self.scheduler_output_manager.prompt_token_views = self.scheduler is None or bool(
                getattr(self.scheduler, "accepts_prompt_token_views", False)
            )
            logger.info(
                f"KV connector rank {mpi_rank()}: {TOKEN_ARRAY_ENV}=1, context prompts reach the connector "
                f"scheduler as "
                f"int32 array views: {'on' if self.scheduler_output_manager.prompt_token_views else 'off'} "
                f"(scheduler {type(self.scheduler).__name__ if self.scheduler is not None else 'none'})"
            )
        self.prefix_reservations_enabled = False
        self._prefix_capability = None
        # Whether the connector scheduler implements a store probe; None until configure_prefix_reservations.
        self._probe_capability = None
        self._next_prefix_reservation_id = 1
        self._prefix_reservations: Dict[int, PrefixReservation] = {}
        self._prefix_requests: Dict[int, LlmRequest] = {}
        self._prefix_loads: Dict[int, PrefixLoad] = {}
        self._prefix_load_requests: Dict[int, LlmRequest] = {}
        self._bound_scheduler_output: Optional[SchedulerOutput] = None
        self._bound_prefix_load_ids: Set[int] = set()
        self._dispatched_prefix_load_ids: Set[int] = set()
        self._local_finished_prefix_load_ids: Set[int] = set()
        #: PREFIX_LANDING_POLL_ENV: whether the pre-scheduling completion step also collects landed loads, and how
        #: many landed loads each collection point took up (logged once per PREFIX_LANDING_LOG_S).
        self._landing_poll = os.environ.get(PREFIX_LANDING_POLL_ENV, "0") == "1"
        self._landing_counts: Dict[str, int] = defaultdict(int)
        self._landing_log_t: Optional[float] = None
        self._prefix_completion_tracker: PrefixLoadCompletionTracker | None = None
        self._deferred_load_terminations: Dict[int, LlmRequest] = {}
        self._finished_load_terminations: List[LlmRequest] = []
        #: Reservations whose load failed on this rank (the worker's report),
        #: until the decision comes back through `finish_prefix_loads`.
        self._local_failed_prefix_load_ids: Set[int] = set()
        #: Requests restarted after a failed load: they recompute instead of
        #: being offered the same stored prefix again, until they retire.
        self._no_offer_request_ids: Set[int] = set()
        #: Failed loads the worker says may be offered again (a load from another rank whose
        #: failure says nothing about the store: `reoffer_after_failed_load`), and the
        #: restarted requests they belong to, which keep the connector's offer.
        self._reoffer_prefix_load_ids: Set[int] = set()
        self._reoffer_request_ids: Set[int] = set()
        #: Requests whose prefix load failed, for the executor to restart.
        self._failed_load_requests: List[LlmRequest] = []
        #: In-pass prefix loads (connectors/landing_gate.py IN_PASS_LOADS_ENV; off until the executor sets a gate):
        #: requests the scheduler kept in their bind pass over an asynchronous load (`keep_prefix_load_in_pass`), and
        #: once their forward is issued, request id -> (request, ticket, pass), until `settle_landings`.
        self._landing_gate = None
        self._in_pass_request_ids: Set[int] = set()
        #: Fetch-at-bind step 1 (landing_gate.FETCH_AT_BIND_ENV, with the gate): request id -> (reservation, ticket)
        #: of each load that went out parked with a ticket in no pass, until it lands, fails or a pass takes it; and
        #: the parked requests the scheduler resumed to compute over their load in flight this pass (request id ->
        #: reservation), until the batch start attaches their tickets or parks them again.
        self._fetch_at_bind = False
        self._parked_landings: Dict[int, Tuple[int, object]] = {}
        self._resumed_in_flight: Dict[int, int] = {}
        #: The kept requests of the batch just reported that will get a ticket (`_select_in_pass`).
        self._in_pass_selected: List[int] = []
        self._landing_requests: Dict[int, Tuple[LlmRequest, object, int]] = {}
        #: The pass being issued (batch start to `close_landing_pass`), the pass whose forward is being enqueued
        #: (`close_landing_pass` to `end_landing_pass`) and whether that forward's wait went in; per pass with loads,
        #: the GPU timing events around its stream's wait, the path (eager / captured) and the host's wait for the
        #: issue (ms), and the passes whose forward never waited (their requests restart).
        self._landing_issuing: Optional[int] = None
        self._landing_open: Optional[int] = None
        self._landing_waited = False
        self._landing_waits: Dict[int, Tuple[object, object, str, float]] = {}
        self._landing_unwaited: Set[int] = set()
        self._landing_stats: Dict[str, int] = defaultdict(int)
        self._landing_stall_ms: List[float] = []
        self._landing_host_ms: List[float] = []
        #: Tickets of passes vetoed after their batch start (`revert_unforwarded_landing`): their loads go on for their
        #: requests, parked; forgotten once they have an outcome (`_finish_dropped_landings`).
        self._landing_orphans: Dict[int, object] = {}
        self._in_pass_log_t: Optional[float] = None
        #: In-pass loads of batches the executor dropped without processing them (their forward raised): retired once
        #: they have an outcome (`_finish_dropped_landings`); the still-alive requests among them, to restart.
        self._landing_dropped: Dict[int, Tuple[LlmRequest, object, int]] = {}
        self._landing_restarts: List[LlmRequest] = []
        self._in_pass_trace = os.environ.get(IN_PASS_TRACE_ENV, "0") == "1"
        #: TLLM_HOST_PHASE_TIMING (the executor sets it, diagnostic): the host phase timer the per-layer hooks are
        #: timed in, as its "layer_hooks" sub-timer; None (untimed) otherwise.
        self.host_timer = None

    @staticmethod
    def validate_attention_dp(
        worker_cls: type[KvCacheConnectorWorker],
        scheduler_cls: type[KvCacheConnectorScheduler],
        *,
        pp_size: int = 1,
        cp_size: int = 1,
    ) -> None:
        if pp_size != 1 or cp_size != 1:
            raise NotImplementedError("Attention-DP KV connector requires PP=1 and CP=1.")
        for connector_cls in (worker_cls, scheduler_cls):
            if getattr(connector_cls, "supports_attention_dp", False) is not True:
                raise NotImplementedError(
                    "The connector must declare supports_attention_dp=True "
                    "and implement owner-local scheduling/transfers against a shared pool."
                )

    def _run_on_leader(
        self,
        f: Callable[[], _SchedulerResult],
        follower: Optional[Callable[[], None]] = None,
        keep_root: bool = False,
    ) -> _SchedulerResult:
        """
        Run locally under ADP, or broadcast the TP leader's result to its workers.

        ``follower``, when given, runs on every non-leader rank before the
        broadcast: a worker's share of collective work the leader's ``f`` does
        (see ``_lookup_follower``). ``keep_root`` (connector metadata only) lets
        the leader keep the object ``f`` built when META_BCAST_KEEP_ROOT_ENV is on.

        Under attention DP every rank is its own leader: the call is made locally
        and nothing is broadcast, because the ranks reach this for different
        requests and a broadcast would pair unrelated calls.
        """
        if self.enable_attention_dp:
            # V2 request callbacks are owner-local. ADP owners can call
            # them in different orders and counts, so never broadcast here.
            return f()
        if self.scheduler is not None:
            assert mpi_rank() == 0, "The scheduler may only exist on rank 0!"
            res = f()
        else:
            if follower is not None:
                follower()
            res = None
        with collective_watch("leader_bcast", fn=getattr(f, "__qualname__", "?")):
            if keep_root and getattr(self, "_meta_bcast_keep_root", False):
                return _broadcast_keep_root(res, is_root=self.scheduler is not None, root=0)
            return mpi_broadcast(res, root=0)

    def _lookup_follower(
        self, request: LlmRequest, num_computed_tokens: int
    ) -> Optional[Callable[[], None]]:
        """A non-leader rank's part in the leader's store lookup, when the worker looks up rank-locally.

        None (nothing to run) unless the worker reports ``rank_local_lookup``,
        in which case the leader's lookup is collective and every rank has to
        join it for the same request.
        """
        if self.scheduler is not None or self.enable_attention_dp:
            return None
        if not getattr(self.worker, "rank_local_lookup", False):
            return None
        return lambda: self.worker.follow_prefix_lookup(request, num_computed_tokens)

    def _probe_at_enqueue(self) -> bool:
        """Whether the worker probes prompts at enqueue (TRTLLM_MOONCAKE_STORE_PROBE_AT_ENQUEUE; TP only)."""
        return (
            not self.enable_attention_dp and getattr(self.worker, "probe_at_enqueue", False) is True
        )

    def enqueue_store_probes(self, items, iteration: int) -> None:
        """Every TP rank, right after the request broadcast: hand the new request items to the worker's probes."""
        if items and self._probe_at_enqueue():
            self.worker.enqueue_store_probes(items, iteration)

    def agree_store_probes(self, iteration: int) -> None:
        """Every TP rank, before the scheduling pass: one agreement on every probe enqueued so far (collective)."""
        if self._probe_at_enqueue():
            self.worker.agree_store_probes(iteration)

    def _lookup_answer_is_local(self) -> bool:
        """Whether a store lookup's answer skips the leader broadcast (the worker's ``local_lookup_answer``).

        Rank-symmetric: it reads only the environment and the configuration, which every TP rank shares, so every
        rank enters or skips the broadcast alike. Never under attention DP, which broadcasts nothing here.
        """
        return (
            not self.enable_attention_dp
            and getattr(self.worker, "rank_local_lookup", False) is True
            and getattr(self.worker, "local_lookup_answer", False) is True
        )

    def _run_lookup_on_leader(
        self,
        f: Callable[[], Tuple[int, bool]],
        request: LlmRequest,
        num_computed_tokens: int,
        loads_async: bool,
        kind: str,
    ) -> Tuple[int, bool]:
        """`_run_on_leader` for a store lookup: the leader's ``(tokens, asynchronous)`` offer on every rank.

        With local lookup answers each follower returns ``(tokens, loads_async and tokens > 0)`` from its own share
        of the collective lookup (``follow_prefix_lookup``), which is the leader's offer by construction, and no
        rank enters the broadcast. ``loads_async`` is what the leader's scheduler answers for a nonempty offer of
        this ``kind`` (a reservation follows the worker's ``lookup_loads_async``; a query is synchronous). Under
        HOSTPATH_SHADOW_ENV the broadcast still runs, every follower answers from it, and a differing local answer
        is logged as ``HOSTPATH_SHADOW_MISMATCH``.

        With rank-local lookups every rank first runs the worker's ``agree_lookup_entry`` (a no-op unless its lookup
        entry check is on, TRTLLM_MOONCAKE_STORE_LOOKUP_ENTRY_CHECK=1): one fixed-width agreement on this lookup's
        inputs, before any rank-dependent early return. Where the ranks disagree every rank answers ``(0, False)``
        alike (nothing offered, nothing entered), instead of some ranks entering the lookup's allreduce while others
        returned before it.
        """
        collective_note(
            site="lookup",
            kind=kind,
            request=getattr(request, "request_id", None),
            computed=num_computed_tokens,
        )
        check = getattr(self.worker, "agree_lookup_entry", None)
        if (
            check is not None
            and not getattr(self, "enable_attention_dp", False)
            and getattr(self.worker, "rank_local_lookup", False) is True
            and not check(request, num_computed_tokens, kind)
        ):
            return 0, False
        if not self._lookup_answer_is_local():
            return self._run_on_leader(f, self._lookup_follower(request, num_computed_tokens))
        shadow = getattr(self, "_hostpath_shadow", False)
        if self.scheduler is not None:
            res = f()
            if shadow:
                with collective_watch("shadow_bcast", kind=kind):
                    mpi_broadcast(res, root=0)
            return res
        tokens = int(self.worker.follow_prefix_lookup(request, num_computed_tokens) or 0)
        local = (tokens, bool(loads_async and tokens > 0))
        if not shadow:
            return local
        with collective_watch("shadow_bcast", kind=kind):
            leader = mpi_broadcast(None, root=0)
        counts = self._lookup_shadow_counts
        counts[0] += 1
        if tuple(leader) != local:
            counts[1] += 1
            logger.error(
                f"HOSTPATH_SHADOW_MISMATCH rank={mpi_rank()} kind={kind} request={request.request_id} "
                f"computed={num_computed_tokens} leader={tuple(leader)} local={local}"
            )
        if counts[0] % HOSTPATH_SHADOW_REPORT_EVERY == 0:
            logger.warning(
                f"HOSTPATH_SHADOW rank={mpi_rank()} lookups_compared={counts[0]} mismatches={counts[1]}"
            )
        return leader

    def _scheduler_has_store_probe(self) -> bool:
        """Whether the connector scheduler overrides the base probe (which always answers None). Leader only."""
        method = getattr(type(self.scheduler), "probe_num_matched_tokens", None)
        return (
            method is not None and method is not KvCacheConnectorScheduler.probe_num_matched_tokens
        )

    def configure_prefix_reservations(self, enabled: bool) -> None:
        """Enable reservations when both connector roles implement the protocol.

        A capacity-only role has no prefix to reserve, and leaving the protocol
        off is what keeps ``reserve_prefix`` -- a leader broadcast per context
        request -- and the per-iteration completion poll out of its path. The
        capability probe below still runs on every rank: it is collective, and
        a role that reads it differently would strand the others. The probe
        carries capacity_only, which must agree for the same reason.
        """
        if self._probe_capability is None:
            # Collective like the capability probe below (every rank configures once). A scheduler that keeps the base
            # probe always answers None, so probe_num_matched_tokens can answer for it on each rank without a broadcast.
            self._probe_capability = bool(self._run_on_leader(self._scheduler_has_store_probe))
        if self._prefix_capability is None:
            scheduler_methods = self._run_on_leader(
                lambda: [
                    getattr(type(self.scheduler), name, None) is not None
                    and getattr(type(self.scheduler), name)
                    is not getattr(KvCacheConnectorScheduler, name)
                    for name in ("reserve_prefix", "release_prefix_reservation")
                ]
            )
            worker_method = getattr(type(self.worker), "get_finished_prefix_loads", None)
            local_probe = (
                worker_method is not None
                and worker_method is not KvCacheConnectorWorker.get_finished_prefix_loads,
                self.capacity_only,
            )
            probe = [local_probe] if self.enable_attention_dp else mpi_allgather(local_probe)
            worker_capabilities = [reports_prefix_loads for reports_prefix_loads, _ in probe]
            capacity_only_ranks = [
                rank for rank, (_, capacity_only) in enumerate(probe) if capacity_only
            ]
            if capacity_only_ranks and len(capacity_only_ranks) != len(probe):
                raise ValueError(
                    "KV connector capacity_only must be the same on every rank, but "
                    f"only rank(s) {capacity_only_ranks} of {len(probe)} report it. "
                    "It gates collectives the other ranks still enter, such as the "
                    "get_finished allgather, so a split hangs rather than fails. "
                    "Give every rank of this server the same connector role."
                )
            capabilities = scheduler_methods + worker_capabilities
            if any(capabilities) and not all(capabilities):
                raise ValueError(
                    "KV connector prefix reservations require reserve_prefix and "
                    "release_prefix_reservation on the scheduler and "
                    "get_finished_prefix_loads on every worker."
                )
            self._prefix_capability = all(capabilities)
        self.prefix_reservations_enabled = (
            enabled and self._prefix_capability and not self.capacity_only
        )
        if self.prefix_reservations_enabled and self._prefix_completion_tracker is None:
            # Under attention DP only the owning rank loads a reservation, so its
            # completion is local (a tracker of size 1); under TP every rank
            # loads its shard and the leader waits for all of them.
            comm = (
                mpi_comm().Dup() if mpi_world_size() > 1 and not self.enable_attention_dp else None
            )
            self._prefix_completion_tracker = PrefixLoadCompletionTracker(comm)

    def reserve_prefix(self, request: LlmRequest, local_end: int) -> Optional[PrefixReservation]:
        """Query once per pending attempt and protect the promised source range."""
        if not self.prefix_reservations_enabled or (
            self.enable_attention_dp and request.is_dummy_request
        ):
            return None
        if _is_dummy_request(request):
            return None
        if request.request_id in self._no_offer_request_ids:
            return None
        if local_end < 0:
            raise ValueError("A prefix reservation cannot start before the prompt")
        existing = self.get_prefix_reservation(request)
        if existing is not None:
            return existing
        if self.has_pending_load(request):
            raise RuntimeError("Cannot reserve a prefix while a load owns this allocation")
        reservation_id = self._next_prefix_reservation_id
        self._next_prefix_reservation_id += 1
        if _COLLECTIVE_TRACE:
            TRACE_RESERVES.append(request.request_id)
        count, is_async = self._run_lookup_on_leader(
            lambda: self.scheduler.reserve_prefix(request, local_end, reservation_id),
            request,
            local_end,
            loads_async=getattr(self.worker, "lookup_loads_async", True),
            kind="reserve",
        )
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError("A prefix reservation must return a nonnegative token count")
        if not isinstance(is_async, bool):
            raise ValueError("A prefix reservation must return a boolean asynchronous mode")
        if count == 0:
            if is_async:
                raise ValueError("An empty prefix reservation cannot load asynchronously")
            return None
        reservation = PrefixReservation(
            reservation_id, request.request_id, local_end, local_end + count, is_async
        )
        self._prefix_reservations[request.request_id] = reservation
        self._prefix_requests[request.request_id] = request
        logger.debug(
            f"KV connector reserved {reservation_id} for request {request.request_id}: "
            f"[{reservation.start}, {reservation.end}), async={is_async}"
        )
        return reservation

    def get_prefix_reservation(self, request: LlmRequest) -> Optional[PrefixReservation]:
        return self._prefix_reservations.get(request.request_id)

    def _release_prefix_range(
        self, request: LlmRequest, reservation: PrefixReservation, start: int, end: int
    ) -> None:
        if start < end and self.scheduler is not None:
            self.scheduler.release_prefix_reservation(
                request, reservation.reservation_id, start, end
            )

    def trim_prefix_reservation(
        self, request: LlmRequest, start: int, end: int
    ) -> Optional[PrefixReservation]:
        """Keep only the requested subrange and release both discarded ends."""
        reservation = self.get_prefix_reservation(request)
        if reservation is None:
            return None
        if not reservation.start <= start <= end <= reservation.end:
            raise ValueError("The accepted prefix must be inside its reservation")
        self._release_prefix_range(request, reservation, reservation.start, start)
        self._release_prefix_range(request, reservation, end, reservation.end)
        if start == end:
            self._prefix_reservations.pop(request.request_id)
            self._prefix_requests.pop(request.request_id)
            return None
        trimmed = PrefixReservation(
            reservation.reservation_id, reservation.request_id, start, end, reservation.is_async
        )
        self._prefix_reservations[request.request_id] = trimmed
        return trimmed

    def release_prefix_reservation(self, request: LlmRequest) -> None:
        """Release an unaccepted promise without affecting a confirmed transfer."""
        reservation = self._prefix_reservations.get(request.request_id)
        if reservation is not None:
            self._release_prefix_range(request, reservation, reservation.start, reservation.end)
            self._prefix_reservations.pop(request.request_id)
            self._prefix_requests.pop(request.request_id)

    def pending_prefix_requests(self) -> List[LlmRequest]:
        return list(self._prefix_requests.values())

    def accept_prefix_load(
        self,
        request: LlmRequest,
        start: int,
        end: int,
        block_ids_by_layer_group: List[List[int]],
    ) -> None:
        """Confirm a transfer against an allocation that survives until completion."""
        reservation = self.trim_prefix_reservation(request, start, end)
        if reservation is None:
            return
        load = PrefixLoad(
            reservation.reservation_id,
            reservation.request_id,
            reservation.start,
            reservation.end,
            reservation.is_async,
            [list(indices) for indices in block_ids_by_layer_group],
            list(request.get_tokens(0)),
            request.cache_salt,
        )
        self._prefix_loads[load.reservation_id] = load
        self._prefix_load_requests[request.request_id] = request
        self._prefix_completion_tracker.track(load.reservation_id)
        logger.debug(
            f"KV connector accepted load {load.reservation_id} for request {request.request_id}: "
            f"[{start}, {end})"
        )
        self._prefix_reservations.pop(request.request_id)
        self._prefix_requests.pop(request.request_id)
        if not load.is_async:
            self.commit_new_matched_tokens(request, end - start, False)
        else:
            request.py_num_connector_matched_tokens = end - start

    def mark_prefix_loads_dispatched(self) -> None:
        """Retain destination ownership before the worker can enqueue a write."""
        self._dispatched_prefix_load_ids.update(self._bound_prefix_load_ids)
        self._bound_prefix_load_ids.clear()
        self._bound_scheduler_output = None

    def has_pending_load(self, request: LlmRequest) -> bool:
        request_id = request.request_id
        return (
            request_id in self._prefix_load_requests
            or request_id in self.new_async_requests.loading
            or request_id in self.pending_async_requests.loading
            or request_id in self.local_finished_async_requests.loading
        )

    def has_pending_loads(self) -> bool:
        return bool(
            self._prefix_load_requests
            or self._finished_load_terminations
            or self.new_async_requests.loading
            or self.pending_async_requests.loading
            or self.local_finished_async_requests.loading
        )

    def release_unstarted_prefix_loads(self, request: LlmRequest) -> None:
        """Abandon accepted work only while no worker has been authorized to write."""
        released = False
        for reservation_id, load in list(self._prefix_loads.items()):
            if (
                load.request_id != request.request_id
                or reservation_id in self._dispatched_prefix_load_ids
            ):
                continue
            released = True
            self._release_prefix_range(request, load, load.start, load.end)
            del self._prefix_loads[reservation_id]
            self._prefix_completion_tracker.forget(reservation_id)
            self._prefix_load_requests.pop(request.request_id)
            self._bound_prefix_load_ids.discard(reservation_id)
            self.scheduler_output_manager.external_loads.pop(request.request_id, None)
            for output in (self._scheduler_output, self._bound_scheduler_output):
                if output is None:
                    continue
                output.prefix_loads = [
                    item for item in output.prefix_loads if item.reservation_id != reservation_id
                ]
                output.new_requests = [
                    item for item in output.new_requests if item.request_id != request.request_id
                ]
                output.cached_requests = [
                    item for item in output.cached_requests if item.request_id != request.request_id
                ]
            if self._bound_scheduler_output is not None:
                # Building again would apply this output's per-request deltas (new tokens, new
                # pages) a second time in a stateful scheduler; one that can narrow the metadata
                # it already built to the trimmed output does that instead.
                rebuild = getattr(self.scheduler, "narrow_connector_meta", None) or getattr(
                    self.scheduler, "build_connector_meta", None
                )
                if _META_WIRE:
                    metadata = _MetaWire.unwrap(
                        self._run_on_leader(
                            lambda: _MetaWire.wrap(rebuild(self._bound_scheduler_output))
                        )
                    )
                elif getattr(self, "_meta_bcast_keep_root", False):
                    metadata = self._run_on_leader(
                        lambda: rebuild(self._bound_scheduler_output), keep_root=True
                    )
                else:
                    metadata = self._run_on_leader(lambda: rebuild(self._bound_scheduler_output))
                _note_saving_requests(self, metadata)
                self.worker.bind_connector_meta(metadata)
        if (
            released
            and request.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
            and not self.has_pending_load(request)
        ):
            # Parked only on the load just abandoned (an early-admitted load cancelled before its dispatch): no
            # transfer is in flight, so the request is a plain context request again and terminates as one.
            request.state = LlmRequestState.CONTEXT_INIT

    def defer_load_termination(self, request: LlmRequest) -> bool:
        """Remember termination while a load still owns the request's pages."""
        if not self.has_pending_load(request):
            return False
        if request.request_id not in self._deferred_load_terminations:
            logger.debug(
                f"KV connector draining load before terminating request {request.request_id}"
            )
        self._deferred_load_terminations[request.request_id] = request
        return True

    def take_finished_load_terminations(self) -> List[LlmRequest]:
        finished = self._finished_load_terminations
        self._finished_load_terminations = []
        return finished

    def query_num_new_matched_tokens(
        self, request: LlmRequest, num_computed_tokens: int
    ) -> Tuple[int, bool]:
        """Query the legacy connector without committing runtime load bookkeeping.

        The connector ABC promises one query per allocation, so a caller must
        reach this at most once per request per allocation whatever it does with
        the result. A caller that cannot consume the whole answer -- one
        allocating per context chunk, where an offer can outrun the reserved
        pages -- records only the part it honours via
        ``commit_new_matched_tokens``.

        Generation-only requests are rejected by the caller, not here: the two
        callers hold different objects. ``get_num_new_matched_tokens`` is handed
        a C++-side ``LlmRequest`` where the flag is a property, while
        ``KVCacheManagerV2`` holds the Python subclass where it is a method, so
        no single spelling of the check reads correctly in both.
        """
        if self.enable_attention_dp and request.is_dummy_request:
            return 0, False
        if self.capacity_only:
            # No page of this cache is registered, so nothing can be loaded
            # into it, and the query would cost the leader broadcast below on
            # every request.
            return 0, False
        if _is_dummy_request(request):
            return 0, False

        num_tokens, load_kv_async = self._run_lookup_on_leader(
            lambda: self.scheduler.get_num_new_matched_tokens(request, num_computed_tokens),
            request,
            num_computed_tokens,
            loads_async=False,
            kind="query",
        )

        if num_tokens == 0 and load_kv_async:
            raise RuntimeError("load_kv_async must be False when num_tokens is 0!")

        return num_tokens, load_kv_async

    def probe_num_matched_tokens(
        self, request: LlmRequest, num_computed_tokens: int
    ) -> Optional[int]:
        """The leader's side-effect-free store estimate for ranking.

        See ``KvCacheConnectorScheduler.probe_num_matched_tokens``. Without
        attention DP this is a broadcast, so every TP rank must call it for the
        same requests in the same order. A leader-side failure answers
        None rather than raising: raising on the leader alone would leave the
        other ranks waiting in the broadcast.
        """
        if self.enable_attention_dp and request.is_dummy_request:
            return None
        if self.capacity_only:
            return None
        if getattr(self, "_probe_capability", None) is False:
            # The scheduler keeps the base probe, which answers None (Mooncake store on the v4 branch). Answer it here
            # on every rank. The broadcast it replaces carried no information, yet it was a leader collective that the
            # ranks had to enter for exactly the same requests, interleaved with reserve_prefix's collective lookup in
            # the same order; when they did not, the ranks deadlocked (ctx ruler env, 11-22: two ranks in this
            # broadcast,
            # two in the reservation lookup's allreduce).
            return None

        def probe() -> Optional[int]:
            try:
                return self.scheduler.probe_num_matched_tokens(request, num_computed_tokens)
            except Exception as error:
                logger.warning(
                    f"KV connector store probe failed for request {request.request_id}; "
                    f"ranking it on the local cache only: {type(error).__name__}: {error}"
                )
                return None

        return self._run_on_leader(probe)

    def commit_new_matched_tokens(
        self, request: LlmRequest, num_tokens: int, load_kv_async: bool
    ) -> None:
        """Register the runtime's side of an answered query.

        ``num_tokens`` is what the runtime will actually consume, which may be
        less than the offer; the unconsumed tail is recomputed locally and the
        connector releases the whole request at ``request_finished``. Must run
        in the iteration the request is scheduled, because every
        ``build_scheduler_output`` consumes and clears ``external_loads`` and
        reads ``new_async_requests.loading``.

        ``load_kv_async`` passes through unmodified even on a short honour, and
        even when nothing is honoured at all -- the one pair
        ``query_num_new_matched_tokens`` rejects on the way in. A connector that
        answered asynchronously has already started the transfer, because a
        parked request is skipped by ``build_scheduler_output`` and so never
        reaches ``start_load_kv``; dropping the flag would leave the request in
        the batch and let prefill write those pages concurrently. So a connector
        must tolerate a load whose result is discarded: the runtime parks the
        request, waits for the load, then computes the range locally and
        overwrites it. There is no way to say otherwise -- the ABC has no
        ``cancel_load``, and a parked request carries no honoured count into
        ``build_connector_meta``.
        """
        if self.enable_attention_dp and request.is_dummy_request:
            return
        if self.capacity_only:
            # Only `build_scheduler_output` consumes `external_loads`, and this
            # role skips it, so an entry recorded here would be carried until
            # the allocation dies.
            return

        # TODO(jthomson04): This part is a bit ugly.
        # When the connector indicates that a request will be loaded
        # asynchronously, we need to suspend its execution. This is
        # problematic, since at the point when this function is called,
        # the request has already been scheduled! Because of this, we
        # need to remove it from our list of scheduled requests
        # (see `take_scheduled_requests_pending_load`).
        if load_kv_async:
            self.new_async_requests.loading[request.request_id] = request

        self.scheduler_output_manager.record_new_matched_tokens(request, num_tokens)

        request.py_num_connector_matched_tokens = num_tokens

    def get_num_new_matched_tokens(self, request: LlmRequest, num_computed_tokens: int) -> int:
        """Query and commit in one step.

        Called from C++ while the block manager holds the radix-tree mutex, so
        the local match and the query are atomic with respect to the tree. That
        caller allocates for the whole prompt in the same call and so never
        honours less than it was offered, which is what makes fusing the two
        safe here.

        ``request`` arrives from C++, which casts it to the base-class
        ``LlmRequest`` rather than the ``_torch`` subclass, so only what
        ``nanobind/batch_manager/bindings.cpp`` binds is readable below.
        """
        if self.capacity_only:
            # Checked ahead of the generation-only refusal, which every request
            # on the disaggregated generation server this role is for would
            # trip. The refusal is about a connector having no story for prompt
            # KV that came from the context worker; one that serves nothing has
            # nothing to refuse.
            return 0

        if request.is_generation_only_request:
            raise RuntimeError("Connector API is not supported for generation-only requests!")

        num_tokens, load_kv_async = self.query_num_new_matched_tokens(request, num_computed_tokens)
        self.commit_new_matched_tokens(request, num_tokens, load_kv_async)
        return num_tokens

    _GROUPED_SCHEDULER_METHODS = (
        "update_state_after_alloc_by_layer_group",
        "request_finished_by_layer_group",
    )

    def _missing_grouped_scheduler_methods(self) -> List[str]:
        """Which per-layer-group forms this scheduler leaves at the base default.

        Collective: the answer is broadcast from the leader, so every rank has to
        take part -- calling it on the leader alone hangs the others.
        """
        return self._run_on_leader(
            lambda: [
                name
                for name in self._GROUPED_SCHEDULER_METHODS
                # A scheduler that does not inherit `KvCacheConnectorScheduler` has no
                # default to be holding, so absence here is not the flat form.
                if getattr(type(self.scheduler), name, None)
                is getattr(KvCacheConnectorScheduler, name)
            ]
        )

    def reject_flat_only_scheduler(self, num_layer_groups: int) -> None:
        """Refuse a scheduler that cannot describe a multi-group cache.

        A page index is scoped to a layer group, so with more than one group the
        flat callbacks are never called and both per-layer-group forms have to
        be implemented. Checked here rather than left to the base defaults,
        which raise on the first scheduled request: by then the model is loaded,
        and the two forms are checked independently, so a connector overriding
        one and leaving the other flat would start up cleanly.

        The scheduler lives on the leader alone, so the answer is broadcast --
        every rank raises, rather than rank 0 failing while the others wait.
        """
        if num_layer_groups <= 1:
            return
        missing = self._missing_grouped_scheduler_methods()
        if not missing:
            return
        raise NotImplementedError(
            f"This KV cache has {num_layer_groups} layer groups, whose page indices "
            "cannot share one list, so the KV connector scheduler must implement "
            f"{' and '.join(missing)}. Implement both per-layer-group forms; the "
            "flat forms they replace are not called for this cache."
        )

    def warn_flat_scheduler_under_swa(self, window_size: Optional[int]) -> None:
        """Warn when a flat-only scheduler meets a single sliding-window group.

        One layer group means the flat callbacks still carry that group's page
        indices, so such a connector runs -- and is allowed to, because refusing
        it would stop connectors that work today. What differs
        is that a sliding window reports ``BAD_PAGE_INDEX`` for every block it has
        passed, and ``-1`` is a valid subscript. The warning is what makes that
        difference findable before it becomes a transfer against another
        request's KV.
        """
        if window_size is None:
            return
        # The probe is collective, so every rank runs it; only the rank holding
        # the scheduler reports, or the message repeats once per rank.
        missing = self._missing_grouped_scheduler_methods()
        if not missing or self.scheduler is None:
            return
        logger.warning(
            "The KV connector scheduler implements only the flat page-index callbacks, and "
            f"this model has a single sliding attention window ({window_size} tokens). Blocks "
            "the window has passed are reported as BAD_PAGE_INDEX (-1) in place, and indexing "
            "a page list with -1 addresses the last page slot of the pool -- another request's "
            "KV. Filter page indices through "
            "tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout.valid_page_slots. See "
            "docs/source/features/kv-cache-connector.md, 'Blocks with no page'."
        )

    def take_failed_async_load_requests(self) -> set[int]:
        """Return source misses only after the worker reports transfer retirement."""
        take = getattr(self.worker, "take_failed_async_load_requests", None)
        return set(take()) if take is not None else set()

    def reset_request_state(self, request: LlmRequest) -> None:
        """Retire bookkeeping only after the allocation's writes have completed."""
        if self.has_pending_load(request):
            raise RuntimeError("Cannot reset connector state while a load owns the allocation")
        self.release_prefix_reservation(request)
        self.scheduler_output_manager.reset_request(request.request_id)
        self.finished_async_loading_requests.pop(request.request_id, None)
        self._deferred_load_terminations.pop(request.request_id, None)
        # The connector's own per-request state is keyed to the allocation too.
        if self.scheduler is not None:
            self.scheduler.request_reset(request)
        saving_ids = getattr(self, "_saving_ids", None)
        if saving_ids is not None:
            # LOCAL_SAVE_FLAG_ENV: the leader forgets the request's state (and whether it saved) here too.
            saving_ids.discard(request.request_id)

    def should_add_sequence(self, request: LlmRequest) -> bool:
        req_id = request.request_id
        return req_id not in self.finished_async_loading_requests

    def has_pending_transfers(self, request_id: int) -> bool:
        """Keep canceled requests allocated until the worker releases DMA access."""
        return request_id in self._prefix_load_requests or any(
            request_id in requests.saving or request_id in requests.loading
            for requests in (
                self.new_async_requests,
                self.pending_async_requests,
                self.local_finished_async_requests,
            )
        )

    def get_pending_transfer_requests(self) -> Dict[int, LlmRequest]:
        """Snapshot requests whose pages are still owned by connector transfers."""
        requests: Dict[int, LlmRequest] = dict(self._prefix_load_requests)
        for transfers in (
            self.new_async_requests,
            self.pending_async_requests,
            self.local_finished_async_requests,
        ):
            requests.update(transfers.loading)
            requests.update(transfers.saving)
        return requests

    def build_scheduler_output(
        self, scheduled_batch: ScheduledRequests, kv_cache_manager: "KVCacheManager"
    ) -> None:
        if self.capacity_only:
            # The output would describe no loads and no saves, and both KV
            # cache managers build one per iteration from `prepare_resources`,
            # which on a generation server is inter-token latency.
            # `handle_metadata` returns early when none was built.
            return
        # In-pass loads: the requests that compute in this forward over their loads are reported like any computing
        # request (their saves are listed -- and dropped by the worker if their load fails); the ones that will get a
        # ticket are chosen here, once, for `issue_landing_tickets`.
        computing = self._select_in_pass(scheduled_batch)
        async_requests = AsyncRequests(
            {},
            {
                **self.new_async_requests.loading,
                **{
                    load.request_id: self._prefix_load_requests[load.request_id]
                    for load in self._prefix_loads.values()
                    if load.is_async and load.request_id not in computing
                },
            },
        )
        self._scheduler_output = self.scheduler_output_manager.build_scheduler_output(
            scheduled_batch, async_requests, kv_cache_manager
        )
        # Every page of this batch is allocated by now; see
        # `KvCacheConnectorWorker.get_allocation_fence`.
        self._allocation_fence = getattr(kv_cache_manager, "wait_allocation_fences", None)
        self._execution_stream = getattr(kv_cache_manager, "execution_stream", None)
        by_id = getattr(kv_cache_manager, "get_page_indices_by_layer_group_for_id", None)
        if by_id is not None and self._local_page_indices is None:
            self._local_page_indices = lambda request_id: by_id(request_id, mask_stale=False)
        if getattr(self, "_local_page_lookup", None) is None:
            self._local_page_lookup = getattr(
                kv_cache_manager, "lookup_local_page_indices_for_id", None
            )
        self._scheduler_output.prefix_loads = [
            load
            for reservation_id, load in self._prefix_loads.items()
            if reservation_id not in self._dispatched_prefix_load_ids
        ]
        if self.enable_attention_dp:
            self._scheduler_output.attention_dp_rank = mpi_rank()

    def num_async_prefix_loads(self) -> int:
        """Asynchronous prefix loads accepted on this rank and not yet retired (dispatched or not)."""
        return sum(1 for load in self._prefix_loads.values() if load.is_async)

    def has_undispatched_prefix_loads(self) -> bool:
        """Whether an accepted prefix load has not been handed to the worker yet (early admission's dispatch check)."""
        return any(rid not in self._dispatched_prefix_load_ids for rid in self._prefix_loads)

    def park_early_prefix_load(self, request: LlmRequest) -> bool:
        """Park a request whose asynchronous prefix load was just accepted during the scheduling scan (early
        admission), outside any batch: the state change and canonical-request record that
        ``take_scheduled_requests_pending_load`` makes for a parked batch member. The load is dispatched with the
        next batch start (``build_scheduler_output`` lists every undispatched prefix load); completion returns the
        request to CONTEXT_INIT (``_finish_load``). False (nothing changed) when no asynchronous load of it exists."""
        if not any(
            load.request_id == request.request_id and load.is_async
            for load in self._prefix_loads.values()
        ):
            return False
        request.state = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
        self._prefix_load_requests[request.request_id] = request
        return True

    def take_scheduled_requests_pending_load(self, scheduled_requests: ScheduledRequests):
        """
        Remove context requests from our list of scheduled requests that are being loaded asynchronously.
        Their destination pages remain owned while computation waits for completion.

        Args:
            scheduled_requests: The scheduled requests.

        Returns:
            The scheduled requests with the context requests that are being loaded asynchronously removed.
        """
        if self.capacity_only:
            # Nothing is offered asynchronously, so both lists below would be
            # rebuilt unchanged once per iteration.
            return

        prefix_loading_ids = {
            load.request_id for load in self._prefix_loads.values() if load.is_async
        }
        for key in ["context_requests_chunking", "context_requests_last_chunk"]:
            allowed_context_requests = []
            for req in getattr(scheduled_requests, key):
                if req.request_id in self._landing_requests:
                    # In-pass load: it computes over its load in flight (or landed); its forward waits for it.
                    allowed_context_requests.append(req)
                    continue
                # If this request is being loaded asynchronously, in
                # addition to removing it from the list of scheduled
                # requests, we also need to update its state.
                prefix_loading = req.request_id in prefix_loading_ids
                if req.request_id in self.new_async_requests.loading or prefix_loading:
                    req.state = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS

                    # Replace the request with the canonical request.
                    if prefix_loading:
                        self._prefix_load_requests[req.request_id] = req
                    else:
                        self.new_async_requests.loading[req.request_id] = req
                else:
                    allowed_context_requests.append(req)
            setattr(scheduled_requests, key, allowed_context_requests)
        self.park_kept_prefix_loads()

    def park_kept_prefix_loads(self) -> None:
        """A request kept in its bind pass that its batch did not take (or that got no ticket), or whose batch start did
        not run (the load then goes out at the top of the next iteration), waits outside the batch like any bind-time
        prefetch: its load goes out without a ticket."""
        for request_id in list(self._in_pass_request_ids):
            request = self._prefix_load_requests.get(request_id)
            if request is not None:
                request.state = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
            self._landing_stats["kept_parked"] += 1
        self._in_pass_request_ids.clear()
        self._in_pass_selected = []
        self._resumed_in_flight.clear()  # parked again: their tickets stay in no pass

    def count_scheduled_requests_pending_load(self, scheduled_requests: ScheduledRequests) -> int:
        """How many context requests `take_scheduled_requests_pending_load` will take out of this batch, known before
        `prepare_resources`.

        Those are the requests already loading asynchronously (as the take sees them) and the first chunks whose prefix
        reservation loads asynchronously: the reservation is made while scheduling (`KVCacheManagerV2.prepare_context`),
        `prepare_resources` accepts it for every context request of the batch it is given, and the take then parks the
        request. The executor pads a rank whose whole batch will park, so the fleet does not veto its forward.
        """
        if self.capacity_only:
            return 0
        loading = set(self.new_async_requests.loading)
        loading.update(load.request_id for load in self._prefix_loads.values() if load.is_async)
        count = 0
        for key in (
            "context_requests_chunking",
            "context_requests_last_chunk",
        ):  # the lists the take walks
            for req in getattr(scheduled_requests, key):
                if (
                    req.request_id in self._landing_requests
                    or req.request_id in self._in_pass_request_ids
                ):
                    continue  # in-pass load: computes in this forward
                if req.request_id in loading:
                    count += 1
                    continue
                reservation = self._prefix_reservations.get(req.request_id)
                if reservation is not None and reservation.is_async:
                    count += 1
        return count

    def handle_metadata(self) -> object:
        if self._scheduler_output is None:
            return

        if _META_WIRE:
            metadata = _MetaWire.unwrap(
                self._run_on_leader(
                    lambda: _MetaWire.wrap(
                        self.scheduler.build_connector_meta(self._scheduler_output)
                    )
                )
            )
        elif getattr(self, "_meta_bcast_keep_root", False):
            metadata = self._run_on_leader(
                lambda: self.scheduler.build_connector_meta(self._scheduler_output), keep_root=True
            )
        else:
            metadata = self._run_on_leader(
                lambda: self.scheduler.build_connector_meta(self._scheduler_output)
            )

        self._bound_prefix_load_ids.update(
            load.reservation_id for load in self._scheduler_output.prefix_loads
        )
        self._bound_scheduler_output = self._scheduler_output
        self._scheduler_output = None

        self.worker.bind_allocation_fence(self._allocation_fence)
        self._allocation_fence = None
        if self._execution_stream is not None:
            self.worker.bind_execution_stream(self._execution_stream)
        if self._local_page_indices is not None:
            self.worker.bind_local_page_indices(self._local_page_indices)
        if getattr(self, "_local_page_lookup", None) is not None:
            self.worker.bind_local_page_lookup(self._local_page_lookup)
        _note_saving_requests(self, metadata)
        self.worker.bind_connector_meta(metadata)

    def confirm_forwarded_saves(self) -> None:
        """The bound metadata's pass ran its forward (`wait_for_save` was called): its saves stand."""
        confirm = getattr(self.scheduler, "confirm_forwarded_saves", None)
        if confirm is not None:
            confirm()

    def revert_unforwarded_saves(self) -> None:
        """The bound metadata's pass was vetoed after `handle_metadata` (no forward, so no `wait_for_save`).

        The scheduler undoes that metadata's save listing, so the requests, scheduled again, list those saves in the
        pass that computes them; the worker drops the metadata. A no-op when nothing unforwarded was built. Rank-local:
        the veto is decided alike on every rank, and only a rank with a scheduler holds save progress.
        """
        revert = getattr(self.scheduler, "revert_unforwarded_saves", None)
        if revert is None:
            return  # a connector without save progress to undo keeps its bound metadata, as before
        revert()
        self.worker._clear_connector_meta()

    def request_finished(
        self,
        req: LlmRequest,
        cache_block_ids: List[int],
        cache_block_ids_by_layer_group: Optional[List[List[int]]] = None,
    ) -> bool:
        """
        Called when a request is finished generating tokens.

        Args:
            req: The request that finished generating tokens.
            cache_block_ids: Flat page slot indices to save from.
            cache_block_ids_by_layer_group: The same, per layer group. Used when
                the connector implements the per-layer-group API.

        Returns:
            Whether the request is performing asynchronous saving
            operations. If true, we do not immediately call
            free_resources on the request.
        """

        if self.enable_attention_dp and req.is_dummy_request:
            return False

        if req.request_id in self.finished_async_loading_requests:
            del self.finished_async_loading_requests[req.request_id]
        self._no_offer_request_ids.discard(req.request_id)
        self._reoffer_request_ids.discard(req.request_id)

        if self.capacity_only:
            # Nothing is registered for a save to read.
            return False
        if _is_dummy_request(req):
            # A padding request has no content to save and nothing to pin.
            return False

        # A caller with no per-group view of the cache leaves this unset, and the
        # flat list is the whole description. Every per-group caller passes one
        # list per layer group, empty lists included, so a request whose cache
        # was already released still reaches the form the connector implements
        # rather than the grouped default's "0 layer groups" refusal.
        def leader_answer() -> bool:
            if cache_block_ids_by_layer_group:
                return self.scheduler.request_finished_by_layer_group(
                    req, cache_block_ids_by_layer_group
                )
            return self.scheduler.request_finished(req, cache_block_ids)

        # LOCAL_SAVE_FLAG_ENV: this rank's own answer, once a metadata that lists its saves was bound (else None).
        saving_ids = (
            getattr(self, "_saving_ids", None)
            if _LOCAL_SAVE_FLAG and not self.enable_attention_dp
            else None
        )
        local = None
        if saving_ids is not None:
            local = req.request_id in saving_ids
            saving_ids.discard(req.request_id)
        if local is not None and _LOCAL_SAVE_FLAG >= 2:
            saving_async = bool(leader_answer()) if self.scheduler is not None else local
        else:
            saving_async = self._run_on_leader(leader_answer)
            if local is not None:
                _save_flag_shadow(self, req, bool(saving_async), local)

        # This is similar to take_scheduled_requests_pending_load.
        # We need to update the request's state to indicate that it's still being used, but isn't schedulable.
        if saving_async:
            self.new_async_requests.saving[req.request_id] = req
            req.state = LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS

        if self.enable_attention_dp:
            self.scheduler_output_manager.reset_request(req.request_id)

        return saving_async

    def has_outstanding_save(self, request_id: int) -> bool:
        """Whether a save this manager accepted for `request_id` is still open.

        True from the `request_finished` that accepted the save until the
        `get_finished` in which every rank reports it complete. A request must
        be offered at most once over that span: `AsyncTransferManager` counts
        transfer claims, so a second accepted offer would leave two claims
        against the single completion that arrives and the request would never
        terminate.
        """
        return any(
            request_id in requests.saving
            for requests in (
                self.new_async_requests,
                self.pending_async_requests,
                self.local_finished_async_requests,
            )
        )

    def get_finished(self) -> List[LlmRequest]:
        """
        Process requests that have finished loading and saving.

        Returns:
            The requests that have newly finished saving.
        """
        if self.capacity_only:
            # Every list below is empty, and the ranks agree on them through an
            # allgather that runs once per iteration -- inter-token latency on
            # the generation server this role is for.
            return []

        if getattr(self, "_finished_round", None) is not None:
            return self._get_finished_pipelined()

        started_loading_req_ids = list(self.new_async_requests.loading_ids)
        finished_gen_req_ids = list(self.new_async_requests.saving_ids)

        # Add the requests to our list of outstanding (still in progress)
        # requests.
        self.pending_async_requests.add_from(self.new_async_requests)

        # Pass these newly finished requests into get_finished, and get
        # the list of requests that have finished saving and loading.
        (finished_saving, finished_loading) = self.worker.get_finished(
            finished_gen_req_ids, started_loading_req_ids
        )

        # Remove the requests from our pending list that have finished locally.
        new_local_finished_async_requests = self.pending_async_requests.extract_by_id(
            set(finished_saving) & self.pending_async_requests.saving_ids,
            set(finished_loading) & self.pending_async_requests.loading_ids,
        )

        # Add these requests to our list of locally finished requests.
        self.local_finished_async_requests.add_from(new_local_finished_async_requests)

        # Broadcast this whole list to all other workers.
        finished_saving = list(self.local_finished_async_requests.saving_ids)
        finished_loading = list(self.local_finished_async_requests.loading_ids)

        # Under attention DP a request lives on one rank only, so "finished on
        # every rank" is "finished here": an intersection over all ranks would
        # never contain it.
        all_results = (
            [(finished_saving, finished_loading)]
            if self.enable_attention_dp
            else mpi_allgather((finished_saving, finished_loading))
        )

        # Find only the requests that have been reported complete by all workers.
        intersect_finished_saving = set.intersection(*[set(res[0]) for res in all_results])
        intersect_finished_loading = set.intersection(*[set(res[1]) for res in all_results])

        # Remove these requests from our list of locally finished requests.
        all_finished = self.local_finished_async_requests.extract_by_id(
            intersect_finished_saving, intersect_finished_loading
        )

        # For requests that have finished loading, move them back to the context state.
        for req in all_finished.loading.values():
            self._finish_load(req, is_async=True)

        self._poll_prefix_loads()

        # Return the requests that have finished saving.
        # The execution loop will call _terminate_request on these requests.
        return list(all_finished.saving.values())

    def _poll_prefix_loads(self) -> None:
        if self.prefix_reservations_enabled:
            self._collect_landed_prefix_loads("tail")
        if self._landing_dropped or self._landing_orphans:
            self._finish_dropped_landings()
        if self.prefix_reservations_enabled and self.enable_attention_dp:
            # Reservation IDs and destination pages belong to this owner.
            # Apply completion before a recovery vote, without waiting for
            # the next rank-zero request broadcast.
            self.finish_prefix_loads(self.take_finished_prefix_loads())

    def _has_registered_async_requests(self) -> bool:
        """Any async save/load not yet agreed finished (the same set on every rank)."""
        return any(
            requests.saving or requests.loading
            for requests in (
                self.new_async_requests,
                self.pending_async_requests,
                self.local_finished_async_requests,
            )
        )

    def _get_finished_pipelined(self) -> List[LlmRequest]:
        """get_finished with the agreement as a pipelined round (TRTLLM_KV_CONNECTOR_FINISHED_PIPELINED)."""
        started_loading_req_ids = list(self.new_async_requests.loading_ids)
        finished_gen_req_ids = list(self.new_async_requests.saving_ids)
        self.pending_async_requests.add_from(self.new_async_requests)
        # Always called: the worker also flushes deferred saves here.
        (finished_saving, finished_loading) = self.worker.get_finished(
            finished_gen_req_ids, started_loading_req_ids
        )
        self.local_finished_async_requests.add_from(
            self.pending_async_requests.extract_by_id(
                set(finished_saving) & self.pending_async_requests.saving_ids,
                set(finished_loading) & self.pending_async_requests.loading_ids,
            )
        )
        round_ = self._finished_round
        all_finished = AsyncRequests(dict(), dict())
        if round_.outstanding:
            # Started by the previous call on every rank. An id every rank reported is still in every rank's locally
            # finished set (entries leave it only through this extraction).
            agreed_saving, agreed_loading = round_.finish()
            all_finished = self.local_finished_async_requests.extract_by_id(
                agreed_saving, agreed_loading
            )
            for req in all_finished.loading.values():
                self._finish_load(req, is_async=True)
        if self._has_registered_async_requests():
            round_.start(
                self.local_finished_async_requests.saving_ids,
                self.local_finished_async_requests.loading_ids,
            )
        else:
            round_.skipped += 1
        self._poll_prefix_loads()
        return list(all_finished.saving.values())

    def _collect_landed_prefix_loads(self, where: str) -> None:
        """Report the prefix loads the worker finished, or failed, since the last call to the completion tracker.

        Called from `get_finished` at every iteration's tail and, with PREFIX_LANDING_POLL_ENV under attention DP,
        once more right before the iteration schedules (`apply_local_prefix_load_completions`).
        """
        finished = (
            set(self.worker.get_finished_prefix_loads())
            & self._dispatched_prefix_load_ids - self._local_finished_prefix_load_ids
        )
        # A worker that restarts failed loads reports them separately; such a
        # load has ended here (nothing is still writing its pages) but its
        # pages are not to be trusted. Reported negated; see the tracker.
        failed_report = getattr(self.worker, "get_failed_prefix_loads", None)
        failed = (
            set(failed_report())
            & self._dispatched_prefix_load_ids - self._local_finished_prefix_load_ids
            if failed_report is not None
            else set()
        )
        finished -= failed
        reoffer = getattr(self.worker, "reoffer_after_failed_load", None)
        if failed and reoffer is not None:
            self._reoffer_prefix_load_ids.update(rid for rid in failed if reoffer(rid))
        self._local_finished_prefix_load_ids.update(finished | failed)
        self._local_failed_prefix_load_ids.update(failed)
        self._prefix_completion_tracker.report(finished | {-rid for rid in failed})
        self._prefix_completion_tracker.poll()
        if self._landing_poll:
            self._note_landings(where, len(finished) + len(failed))

    def _note_landings(self, where: str, count: int) -> None:
        """PREFIX_LANDING_POLL_ENV: count landed loads per collection point; one INFO line per PREFIX_LANDING_LOG_S."""
        self._landing_counts[where] += count
        now = time.monotonic()
        if self._landing_log_t is None:
            self._landing_log_t = now
            return
        elapsed = now - self._landing_log_t
        if elapsed < PREFIX_LANDING_LOG_S:
            return
        counts = self._landing_counts
        logger.info(
            f"prefix landing poll: over {elapsed:.0f} s, landed loads taken up at the iteration tail "
            f"{counts['tail']}, right before scheduling {counts['before_schedule']} (rank {mpi_rank()})"
        )
        self._landing_counts = defaultdict(int)
        self._landing_log_t = now

    def estimate_prefix_tokens(self, request: LlmRequest, local_end: int) -> int:
        """Tokens the connector could serve beyond ``local_end``, without reserving them.

        For admission heuristics (shortest-prefill-first, the started-context
        bound) that would otherwise price a request served from the connector as
        a cold prompt. Side-effect free on the connector's request state. Only
        answered owner-local (attention DP): under tensor parallelism the
        scheduler is on rank 0 and a per-rank heuristic call would need a
        collective, so 0 is returned there.
        """
        if self.capacity_only or _is_dummy_request(request):
            return 0
        if not self.enable_attention_dp:
            return 0
        if self.scheduler is None:
            return 0
        if (
            request.request_id in self._no_offer_request_ids
            and getattr(self.scheduler, "_kv_pool", None) is not None
        ):
            # TRTLLM_KV_POOL: a request restarting from its prompt is offered nothing, so it is never priced by a
            # prefix it will not load (its lookup answer may still be held for it).
            return 0
        estimate = getattr(self.scheduler, "estimate_prefix_tokens", None)
        if estimate is None:
            return 0
        return max(0, int(estimate(request, local_end)))

    def apply_local_prefix_load_completions(self) -> int:
        """Attention DP: retire this rank's completed prefix loads, locally.

        Under tensor parallelism the leader's completion decisions travel in the
        ordered request broadcast so every rank applies them in the same order.
        Under attention DP a reservation belongs to one rank, so that rank
        applies its own completions; rank 0 must not broadcast its ids (they
        name nothing on the other ranks). Returns how many were applied.

        With PREFIX_LANDING_POLL_ENV it first collects the loads that landed since
        the last iteration's tail, so a load that lands between the tail and this
        pass computes in this pass rather than the next one (rank-local here: the
        tracker of a rank's own reservations exchanges nothing).
        """
        if not self.enable_attention_dp or not self.prefix_reservations_enabled:
            return 0
        if self._landing_poll and self.worker is not None:
            self._collect_landed_prefix_loads("before_schedule")
        completed = self.take_finished_prefix_loads()
        if completed:
            self.finish_prefix_loads(completed)
        return len(completed)

    def take_finished_prefix_loads(self) -> list[int]:
        """Return leader completion decisions for the next request broadcast."""
        if not self.prefix_reservations_enabled or self.scheduler is None:
            return []
        return self._prefix_completion_tracker.take_completed()

    def finish_prefix_loads(self, reservation_ids: list[int]) -> None:
        """Apply ordered completion decisions before scheduling on every worker.

        A negative id is reservation -id ended with a failed load on some rank.
        Its request is not resumed: it is queued for `take_failed_load_requests`,
        and the executor drops its allocation and lets it recompute (no connector
        offer for that request again).
        """
        if self._fetch_at_bind:
            self._collect_opened_landings()
        for decision in reservation_ids:
            reservation_id = abs(decision)
            failed = decision < 0
            load = self._prefix_loads.get(reservation_id)
            if load is None:
                continue
            if load.request_id in self._landing_requests:
                # In-pass load: its request is in a batch; `settle_landings` retires it once its pass completed.
                continue
            if self._parked_landings:
                self._forget_parked_landing(load.request_id)
            if reservation_id not in self._local_finished_prefix_load_ids:
                raise RuntimeError(f"Prefix load {reservation_id} has not finished locally")
            request = self._prefix_load_requests[load.request_id]
            _mcb = getattr(
                request, "py_mcb", None
            )  # MCB diagnostics: when the executor saw the load complete
            if _mcb is not None:
                _mcb["tr"] = time.time()
                _mcb["rid"] = reservation_id
            self._release_prefix_range(request, load, load.start, load.end)
            del self._prefix_loads[reservation_id]
            del self._prefix_load_requests[load.request_id]
            self._dispatched_prefix_load_ids.remove(reservation_id)
            self._local_finished_prefix_load_ids.remove(reservation_id)
            self._local_failed_prefix_load_ids.discard(reservation_id)
            self._prefix_completion_tracker.forget(reservation_id)
            reoffer = reservation_id in self._reoffer_prefix_load_ids
            self._reoffer_prefix_load_ids.discard(reservation_id)
            if failed and request.request_id not in self._deferred_load_terminations:
                logger.warning(
                    f"KV connector: prefix load {reservation_id} of request {request.request_id} "
                    f"[{load.start}, {load.end}) failed; the request restarts and "
                    + ("may be offered a prefix again" if reoffer else "recomputes")
                )
                request.state = LlmRequestState.CONTEXT_INIT
                if reoffer:
                    self._reoffer_request_ids.add(request.request_id)
                else:
                    self._no_offer_request_ids.add(request.request_id)
                self._failed_load_requests.append(request)
                continue
            self._finish_load(request, is_async=load.is_async)
            note = getattr(self.scheduler, "note_prefix_load_applied", None)
            if note is not None and request.state == LlmRequestState.CONTEXT_INIT:
                note(
                    request
                )  # resumed: schedulable from the next pass (a connector's readout, e.g. a timeline)

    def take_failed_load_requests(self) -> List[LlmRequest]:
        """Requests whose prefix load failed, for the executor to drop and restart."""
        failed, self._failed_load_requests = self._failed_load_requests, []
        return failed

    def offer_once_more(self, request: LlmRequest) -> None:
        """A restarted request the executor runs again with the pool (PyExecutor._restart_failed_landings under
        TRTLLM_KV_POOL_INPASS_RESTART_KEEPS_POOL): the connector offers it a prefix again -- a fresh lookup --
        instead of keeping it off (`mark_no_offer`); the executor bounds how many times."""
        self._no_offer_request_ids.discard(request.request_id)
        self._reoffer_request_ids.discard(request.request_id)

    def mark_no_offer(self, request: LlmRequest) -> None:
        """Keep a restarted request off the connector until it retires (survives a reset).

        A request whose failed load the worker marked re-offerable stays on the connector instead (once).
        """
        if request.request_id in self._reoffer_request_ids:
            self._reoffer_request_ids.discard(request.request_id)
            return
        self._no_offer_request_ids.add(request.request_id)

    # ---- In-pass prefix loads (connectors/landing_gate.py IN_PASS_LOADS_ENV) ----

    def set_landing_gate(self, gate) -> None:
        """Turn in-pass prefix loads on (the executor, once it checked they apply; rank-local, attention DP only)."""
        from .landing_gate import FETCH_AT_BIND_ENV

        self._landing_gate = gate
        self._fetch_at_bind = (
            gate is not None and os.environ.get(FETCH_AT_BIND_ENV, "0").strip() == "1"
        )

    def _collect_opened_landings(self) -> None:
        """Fetch-at-bind step 1: the tickets the worker opened for the loads it queued parked (in no pass), by
        request; one whose load is already gone is forgotten."""
        take = getattr(self.worker, "take_opened_landings", None)
        if take is None:
            return
        for reservation_id, ticket in take().items():
            load = self._prefix_loads.get(reservation_id)
            if load is not None:
                self._parked_landings[load.request_id] = (reservation_id, ticket)
            else:
                self._landing_gate.forget(reservation_id)

    def _forget_parked_landing(self, request_id: int) -> None:
        """Fetch-at-bind step 1: the parked load of `request_id` was taken up the ordinary way (it landed or failed
        before any pass took its ticket): its ticket goes."""
        entry = self._parked_landings.pop(request_id, None)
        if entry is None:
            return
        self._landing_gate.forget(entry[0])
        self.worker.forget_landing(request_id)

    def parked_in_flight(self, request: LlmRequest) -> bool:
        """Fetch-at-bind step 1: whether `request` waits outside the batch for a load that went out with a ticket and
        has not settled (neither landed nor failed): a pass may compute over it (`resume_parked_in_flight`)."""
        if not self._fetch_at_bind:
            return False
        self._collect_opened_landings()
        entry = self._parked_landings.get(request.request_id)
        return (
            entry is not None
            and request.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
            and self._landing_gate.outcome(entry[1]) is None
        )

    def resume_parked_in_flight(self, request: LlmRequest) -> bool:
        """Fetch-at-bind step 1 (the scheduler, before it builds the pass): `request`, parked for its load in flight,
        becomes a schedulable context request again and computes in this pass over its load, like a first chunk kept
        in its bind pass: the batch start attaches its ticket to the pass (`issue_landing_tickets`), or parks it again
        when the batch does not take it, the pass is full or its load failed meanwhile."""
        if not self.parked_in_flight(request):
            return False
        request.state = LlmRequestState.CONTEXT_INIT
        self._prefix_load_requests[request.request_id] = request
        self._in_pass_request_ids.add(request.request_id)
        self._resumed_in_flight[request.request_id] = self._parked_landings[request.request_id][0]
        self._landing_stats["resumed_in_flight"] += 1
        return True

    @property
    def in_pass_loads_enabled(self) -> bool:
        return self._landing_gate is not None

    def keep_prefix_load_in_pass(self, request: LlmRequest) -> bool:
        """`park_early_prefix_load`'s in-pass counterpart (bind-time prefetch): `request`, whose asynchronous prefix
        load was just accepted, stays a schedulable first chunk and computes in this pass over its load in flight. If
        the pass's batch does not take it, the batch start parks it like any prefetch. False (nothing changed) when
        in-pass loads are off or no asynchronous load of it exists."""
        if self._landing_gate is None or not any(
            load.request_id == request.request_id and load.is_async
            for load in self._prefix_loads.values()
        ):
            return False
        self._prefix_load_requests[request.request_id] = request
        self._in_pass_request_ids.add(request.request_id)
        self._landing_stats["kept"] += 1
        return True

    def _select_in_pass(self, scheduled_requests: ScheduledRequests) -> Set[int]:
        """The requests of this batch that compute over in-pass loads: the unsettled ones from earlier passes, and the
        first `cap_per_pass` requests kept in this bind pass (recorded for `issue_landing_tickets`; the rest of the kept
        ones are parked at the batch start)."""
        if self._landing_gate is None:
            return set()
        if not scheduled_requests.context_requests:
            return (
                set()
            )  # an empty build (a parked-load dispatch, a mini-batch) keeps this pass's selection
        computing = set()
        selected: List[int] = []
        cap = self._landing_gate._cap
        for key in ("context_requests_chunking", "context_requests_last_chunk"):
            for req in getattr(scheduled_requests, key):
                if req.request_id in self._landing_requests:
                    computing.add(req.request_id)
                elif req.request_id in self._in_pass_request_ids and len(selected) < cap:
                    selected.append(req.request_id)
        self._in_pass_selected = selected
        return computing | set(selected)

    def issue_landing_tickets(self, scheduled_requests: ScheduledRequests) -> None:
        """Batch start, before `take_scheduled_requests_pending_load`: if this forward's batch carries requests kept in
        their bind pass, open a landing-gate pass for it and give each one's load a ticket, which the worker attaches in
        `start_load_kv`. A kept request the batch did not take, or over the pass's cap, gets none and is parked."""
        self._landing_issuing = None
        if self._landing_open is not None:
            self.end_landing_pass()  # the previous forward never reached `end_landing_pass` (it raised)
        gate = self._landing_gate
        selected, self._in_pass_selected = set(self._in_pass_selected), []
        if gate is None or not selected:
            self._resumed_in_flight.clear()
            return
        kept = [
            req
            for key in ("context_requests_chunking", "context_requests_last_chunk")
            for req in getattr(scheduled_requests, key)
            if req.request_id in selected and req.request_id in self._in_pass_request_ids
        ]
        if len(kept) != len(selected):
            raise RuntimeError(
                f"KV connector rank {mpi_rank()}: {len(selected)} in-pass load(s) were reported to the connector for "
                f"this forward but {len(kept)} are in its batch at the batch start"
            )
        number = gate.begin_pass()
        tickets = {}
        try:
            for req in kept:
                resumed = self._resumed_in_flight.pop(req.request_id, None)
                if resumed is not None:
                    # Fetch-at-bind step 1: its load went out parked; its ticket joins this pass (None: the pass is
                    # full or the load failed meanwhile -- the take below parks it again, its failure goes the failed
                    # load's way). The worker has the ticket already.
                    ticket = gate.attach(number, resumed)
                    if ticket is None:
                        continue
                    self._parked_landings.pop(req.request_id, None)
                    req.py_landing_ticket = ticket
                    self._landing_requests[req.request_id] = (req, ticket, number)
                    self._in_pass_request_ids.discard(req.request_id)
                    self._landing_stats["attached"] += 1
                    continue
                reservation_id = next(
                    (
                        rid
                        for rid, load in self._prefix_loads.items()
                        if load.request_id == req.request_id
                        and load.is_async
                        and rid not in self._dispatched_prefix_load_ids
                    ),
                    None,
                )
                ticket = (
                    gate.add_load(number, reservation_id) if reservation_id is not None else None
                )
                if ticket is None:
                    continue
                req.py_landing_ticket = ticket
                tickets[reservation_id] = ticket
                self._landing_requests[req.request_id] = (req, ticket, number)
                self._in_pass_request_ids.discard(req.request_id)
        finally:
            # Closed now, before anything of the batch start or the forward can raise: no load joins it later. Each of
            # its loads gets an outcome -- landed, failed, or failed unclaimed by the watchdog (a ticket whose load
            # never went out) -- whatever becomes of its forward.
            gate.close_pass(number)
            self._resumed_in_flight.clear()  # those not attached are parked again by the take
        self._landing_issuing = number
        self._landing_stats["passes"] += 1
        self._landing_stats["loads"] += len(tickets)
        self.worker.set_landing_tickets(tickets)

    def close_landing_pass(self) -> None:
        """Batch start, after `start_load_kv`: the pass's loads are out. Its forward, enqueued next, waits for them
        before its first decoder layer (eager) or before its graph launch (captured): the host until each is issued,
        then the stream for their completion events."""
        number, self._landing_issuing = self._landing_issuing, None
        if number is None:
            return
        if self._landing_gate.has_loads(number):
            self._landing_open = number
            self._landing_waited = False

    def before_graph_replay(self) -> None:
        """Breakable prefill CUDA graphs: right before a captured forward is launched (its decoder layers' pre-hooks do
        not run on replay)."""
        if self._landing_open is not None:
            self._wait_for_landing("captured")

    def _wait_for_landing(self, path: str) -> None:
        """The host waits until every load of the open pass is issued (its copies and scan enqueued, its completion
        event recorded; a load nobody claimed in time is failed, a claimed one never issued aborts), then the stream
        waits on those recorded events: dependencies CUDA sees, so no work of the loader can queue behind the wait."""
        if self._landing_waited:
            return
        if torch.cuda.is_current_stream_capturing():
            return  # never into a graph: the events change every forward
        number = self._landing_open
        stream = torch.cuda.current_stream()
        t0 = time.monotonic()
        events, unclaimed = self._landing_gate.wait_issued(number)
        host_ms = (time.monotonic() - t0) * 1000.0
        if unclaimed:
            self.worker.report_landing_failures(
                unclaimed, "no loader claimed it in time (the waiting executor)"
            )
        began = torch.cuda.Event(enable_timing=True)
        ended = torch.cuda.Event(enable_timing=True)
        began.record(stream)
        for event in events:
            stream.wait_event(event.raw)
        ended.record(stream)
        self._landing_waited = True
        self._landing_waits[number] = (began, ended, path, host_ms)
        self._landing_stats["waits_" + path] += 1

    def end_landing_pass(self) -> None:
        """After the forward is enqueued: a forward that computed over in-flight loads without waiting for them (no
        decoder-layer pre-hook ran and no graph replay was announced) read pages its loads may not have reached; its
        requests are settled as failed (they restart)."""
        number, self._landing_open = self._landing_open, None
        if number is None or self._landing_waited:
            return
        self._landing_unwaited.add(number)
        self._landing_stats["unwaited"] += 1
        logger.error(
            f"KV connector rank {mpi_rank()}: the forward of landing pass {number} never waited for its in-pass loads "
            "(no decoder-layer pre-hook or graph-replay hook ran); its requests restart"
        )

    def revert_unforwarded_landing(self) -> None:
        """The forward of the pass just issued was vetoed after its batch start: its in-pass requests did not compute,
        so they wait outside the batch for their loads like any prefetch (the tickets still resolve; nothing waits)."""
        number, self._landing_open = self._landing_open, None
        if number is None:
            return
        for request_id, (request, ticket, issued) in list(self._landing_requests.items()):
            if issued != number:
                continue
            del self._landing_requests[request_id]
            self._landing_orphans[ticket.reservation_id] = ticket
            request.py_landing_ticket = None
            request.state = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
            self.worker.forget_landing(request_id)
            self._landing_stats["vetoed"] += 1

    def drop_landings(self, requests) -> None:
        """The executor dropped the batches of `requests` without processing them (their forward raised, and
        `_handle_errors` failed every active request): their passes are never settled. Each in-pass load among them is
        retired once it has an outcome -- until then its pages are its load's (`_finish_dropped_landings`, also at every
        iteration tail). Nothing of such a request is committed or handed off (its batch's outputs are never read), a
        save of it is dropped by the worker unless its load landed (the pass's saves exist only if its whole forward
        was enqueued), a termination that waited for the load completes, and a request still alive restarts."""
        self._landing_open = None
        for request in requests:
            entry = self._landing_requests.pop(request.request_id, None)
            if entry is None:
                continue
            self._landing_dropped[request.request_id] = entry
            self._landing_stats["dropped"] += 1
            number = entry[2]
            if not any(other[2] == number for other in self._landing_requests.values()):
                self._landing_waits.pop(number, None)
                self._landing_unwaited.discard(number)
        self._finish_dropped_landings()

    def _finish_dropped_landings(self) -> None:
        gate = self._landing_gate
        for reservation_id, ticket in list(self._landing_orphans.items()):
            if gate.outcome(ticket) is not None:
                del self._landing_orphans[reservation_id]
                gate.forget(reservation_id)
        for request_id, (request, ticket, number) in list(self._landing_dropped.items()):
            if gate.outcome(ticket) is None:
                continue  # its load may still be writing its pages
            del self._landing_dropped[request_id]
            if self._in_pass_trace:
                self._trace_landing(request, ticket, number, "dropped")
            self._retire_landing_load(request, ticket.reservation_id, failed=True)
            gate.forget(ticket.reservation_id)
            request.py_landing_ticket = None
            self.worker.forget_landing(request_id)
            if request_id in self._deferred_load_terminations:
                self._finished_load_terminations.append(
                    self._deferred_load_terminations.pop(request_id)
                )
            elif request.state != LlmRequestState.GENERATION_COMPLETE:
                self._landing_restarts.append(request)

    def take_landing_restarts(self) -> List[LlmRequest]:
        """Requests of a dropped batch still alive once their in-pass load was retired: the executor restarts them."""
        restarts, self._landing_restarts = self._landing_restarts, []
        return restarts

    def landing_settled_ok(self, request: LlmRequest) -> bool:
        """Whether `request` may be scheduled again: it has no unsettled in-pass load, or that load landed and its
        pass's forward waited for it (its next chunk's forward then follows the bytes on the GPU)."""
        entry = self._landing_requests.get(request.request_id)
        if entry is None:
            return True
        _, ticket, number = entry
        return number not in self._landing_unwaited and self._landing_gate.outcome(ticket) is True

    def settle_landings(
        self, requests
    ) -> Tuple[List[LlmRequest], List[LlmRequest], List[LlmRequest]]:
        """Once the pass that computed over in-flight loads has completed on the GPU (its sampler event synchronized):
        each such request among `requests` has its load's outcome. Retire those loads here (rank-local) and return
        (landed, failed, dropped): a landed request's KV stands; a failed one computed over pages its prefix never
        reached -- nothing of it may be stored, handed off or committed, and it restarts (the executor); a dropped one
        failed too, but its termination was waiting for the load (it was cancelled): it leaves the batch like a failed
        one and is handed to the termination path instead of restarting. A landed request whose termination was
        waiting is handed to the termination path as well and stays in its batch."""
        gate = self._landing_gate
        landed: List[LlmRequest] = []
        failed: List[LlmRequest] = []
        dropped: List[LlmRequest] = []
        if gate is None or not self._landing_requests:
            return landed, failed, dropped
        passes = set()
        for request in requests:
            entry = self._landing_requests.pop(request.request_id, None)
            if entry is None:
                continue
            _, ticket, number = entry
            passes.add(number)
            outcome = gate.wait_outcome(ticket, LANDING_JUDGE_WAIT_S)
            if number in self._landing_unwaited:
                outcome = False
            elif outcome is None:
                logger.error(
                    f"KV connector rank {mpi_rank()}: in-pass load {ticket.reservation_id} of request "
                    f"{request.request_id} has no outcome after its pass completed; the request restarts"
                )
                outcome = False
            if self._in_pass_trace:
                self._trace_landing(request, ticket, number, "landed" if outcome else "failed")
            self._retire_landing_load(request, ticket.reservation_id, failed=not outcome)
            gate.forget(ticket.reservation_id)
            request.py_landing_ticket = None
            self.worker.forget_landing(request.request_id)
            self._landing_stats["landed" if outcome else "failed"] += 1
            if request.request_id in self._deferred_load_terminations:
                self._finished_load_terminations.append(
                    self._deferred_load_terminations.pop(request.request_id)
                )
                if not outcome:
                    dropped.append(request)
                continue
            (landed if outcome else failed).append(request)
        for number in passes:
            if any(entry[2] == number for entry in self._landing_requests.values()):
                continue
            self._landing_unwaited.discard(number)
            waits = self._landing_waits.pop(number, None)
            if waits is not None:
                self._landing_stall_ms.append(waits[0].elapsed_time(waits[1]))
                self._landing_host_ms.append(waits[3])
        self._log_landings()
        return landed, failed, dropped

    def _trace_landing(self, request: LlmRequest, ticket, number: int, outcome: str) -> None:
        """IN_PASS_TRACE_ENV: the settled in-pass load of `request` (before its load's bookkeeping is retired)."""
        load = self._prefix_loads.get(ticket.reservation_id)
        span = f"[{load.start}, {load.end})" if load is not None else "[-1, -1)"
        logger.info(
            f"in-pass load: request {request.request_id} prompt {getattr(request, 'prompt_len', -1)} prefix {span} "
            f"pass {number} {outcome} at {time.time():.3f} (rank {mpi_rank()})"
        )

    def _retire_landing_load(self, request: LlmRequest, reservation_id: int, failed: bool) -> None:
        """`finish_prefix_loads`'s bookkeeping for an in-pass load, without returning its request to the context
        state (it computed already)."""
        load = self._prefix_loads.pop(reservation_id, None)
        if load is not None:
            self._release_prefix_range(request, load, load.start, load.end)
            self._prefix_completion_tracker.forget(reservation_id)
        self._prefix_load_requests.pop(request.request_id, None)
        self._dispatched_prefix_load_ids.discard(reservation_id)
        self._bound_prefix_load_ids.discard(reservation_id)
        self._local_finished_prefix_load_ids.discard(reservation_id)
        self._local_failed_prefix_load_ids.discard(reservation_id)
        reoffer = reservation_id in self._reoffer_prefix_load_ids
        self._reoffer_prefix_load_ids.discard(reservation_id)
        if failed and reoffer:
            self._reoffer_request_ids.add(request.request_id)

    def _log_landings(self) -> None:
        """One INFO line per PREFIX_LANDING_LOG_S: in-pass loads issued, landed, failed; waits; host and GPU wait
        percentiles."""
        now = time.monotonic()
        if self._in_pass_log_t is None:
            self._in_pass_log_t = now
            return
        elapsed = now - self._in_pass_log_t
        if elapsed < PREFIX_LANDING_LOG_S:
            return
        stats = self._landing_stats

        def percentiles(values):
            v = sorted(values)
            if not v:
                return "none"
            return (
                f"p50 {v[len(v) // 2]:.2f} ms, p90 {v[min(len(v) - 1, 9 * len(v) // 10)]:.2f} ms, "
                f"p99 {v[min(len(v) - 1, 99 * len(v) // 100)]:.2f} ms, max {v[-1]:.2f} ms"
            )

        stall = percentiles(self._landing_stall_ms)
        host = percentiles(self._landing_host_ms)
        logger.info(
            f"in-pass loads (rank {mpi_rank()}): over {elapsed:.0f} s, kept {stats['kept']} (parked after all "
            f"{stats['kept_parked']}), passes {stats['passes']} with {stats['loads']} loads, landed {stats['landed']}, "
            f"failed {stats['failed']}, vetoed {stats['vetoed']}, dropped {stats['dropped']}, waits eager "
            f"{stats['waits_eager']} / captured "
            f"{stats['waits_captured']}, never waited {stats['unwaited']}; host wait for the issue per pass {host}; "
            f"GPU wait per pass {stall}"
        )
        self._landing_stats = defaultdict(int)
        self._landing_stall_ms = []
        self._landing_host_ms = []
        self._in_pass_log_t = now

    def shutdown(self) -> None:
        try:
            round_ = getattr(self, "_finished_round", None)
            if round_ is not None and round_.outstanding:
                round_.finish()  # every rank started it, so it completes; do not leave it in flight
            self.worker.shutdown()
        finally:
            if self._prefix_completion_tracker is not None:
                self._prefix_completion_tracker.close()

    def _finish_load(self, request: LlmRequest, is_async: bool) -> None:
        if request.request_id in self._deferred_load_terminations:
            request = self._deferred_load_terminations.pop(request.request_id)
            self._finished_load_terminations.append(request)
        elif is_async:
            request.state = LlmRequestState.CONTEXT_INIT
            self.finished_async_loading_requests[request.request_id] = request

    def update_state_after_alloc(
        self,
        req: LlmRequest,
        block_ids: List[int],
        block_ids_by_layer_group: Optional[List[List[int]]] = None,
    ) -> None:
        if self.scheduler is None or self.capacity_only or _is_dummy_request(req):
            return
        # A cache that reports per layer group is reported that way, whatever
        # the group count -- including one empty list per group for a request
        # whose cache is already gone. The connector's own default folds a single
        # group back to the flat form, so a connector written against that keeps
        # receiving exactly what it always has. A caller with no per-group view
        # leaves this unset and the flat list is the whole description.
        if block_ids_by_layer_group:
            self.scheduler.update_state_after_alloc_by_layer_group(req, block_ids_by_layer_group)
        else:
            self.scheduler.update_state_after_alloc(req, block_ids)

    def set_scheduler_output(self, scheduler_output: SchedulerOutput):
        if self._scheduler_output is not None:
            loads = {load.reservation_id: load for load in self._scheduler_output.prefix_loads}
            loads.update({load.reservation_id: load for load in scheduler_output.prefix_loads})
            scheduler_output.prefix_loads = list(loads.values())
        self._scheduler_output = scheduler_output

    def layer_pre_hook(self, module, *args):
        timer = self.host_timer
        if timer is not None:
            with timer.sub("layer_hooks"):
                if _FORWARD_SUBS:
                    with timer.sub("layer_hooks.pre"):
                        self._layer_pre_hook(module)
                else:
                    self._layer_pre_hook(module)
        else:
            self._layer_pre_hook(module)

    def _layer_pre_hook(self, module):
        if self._landing_open is not None:
            # In-pass loads: the first decoder layer of the forward waits for the pass's loads (layer 0 is a
            # sliding-window layer that reads the loaded window pages: the wait cannot move to a later layer).
            self._wait_for_landing("eager")
        self.worker.wait_for_layer_load(module.layer_idx, torch.cuda.current_stream())

    def layer_post_hook(self, module, *args):
        timer = self.host_timer
        if timer is not None:
            with timer.sub("layer_hooks"):
                if _FORWARD_SUBS:
                    with timer.sub("layer_hooks.post"):
                        self.worker.save_kv_layer(module.layer_idx, torch.cuda.current_stream())
                else:
                    self.worker.save_kv_layer(module.layer_idx, torch.cuda.current_stream())
        else:
            self.worker.save_kv_layer(module.layer_idx, torch.cuda.current_stream())

    def wait_for_initialization(self):
        if self.scheduler is not None:
            self.scheduler.wait_for_initialization()

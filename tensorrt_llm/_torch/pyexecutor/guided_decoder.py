# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
import os
import time
from dataclasses import dataclass
from queue import Empty, Queue
from typing import (TYPE_CHECKING, Callable, Dict, Iterable, List, Optional,
                    Tuple)

import llguidance
import numpy as np
import torch

from tensorrt_llm.llmapi.llm_args import GuidedDecodingConfig

from ..._utils import nvtx_range, nvtx_range_debug, prefer_pinned
from ...bindings.executor import GuidedDecodingParams
from ...bindings.internal.batch_manager import LlmRequestType
from ...logger import logger
from ..host_completion import host_completion_event
from ..hostfunc import drain_captured_hostfuncs, hostfunc
from .grammar_matcher import (GrammarMatcher, LLGuidanceMatcherFactory,
                              XGrammarMatcherFactory)
from .llm_request import LlmRequest
from .scheduler import ScheduledRequests

if TYPE_CHECKING:
    from ..speculative.grammar_jump_forward import GrammarJumpForward


def rows_have_valid_token(rows: np.ndarray,
                          vocab_size_padded: int) -> List[bool]:
    """For each filled next-token bitmask row (a 2-D int32 array), whether it allows at least one token.

    A grammar state with no valid continuation produces an all-zero row, which
    would mask the whole logits row to -inf and make softmax return NaN for it.

    Only the bits below `vocab_size_padded` are counted: the trailing bits of a
    partial last word are never read by the apply kernel and are not guaranteed
    to be cleared by the backends, so counting them could report a dead-end row
    as valid. One OR-reduction over the whole block costs a few microseconds per
    row. A torch reduction would start torch's intra-op thread pool, which costs
    about 1.3 ms with 144 threads whatever the size.
    """
    num_words, num_tail_bits = divmod(vocab_size_padded, 32)
    ok = np.bitwise_or.reduce(rows[:, :num_words], axis=1) != 0
    if num_tail_bits:
        ok |= (rows[:, num_words] & ((1 << num_tail_bits) - 1)) != 0
    return ok.tolist()


@dataclass(slots=True)
class GuidedRequest:
    """A snapshot of an LlmRequest that contains relevant fields for guided decoding.

    The instances of this class should be produced on the host and consumed on the device (by hostfunc).
    """
    guided_decoding_params: Optional[GuidedDecodingParams] = None

    request_id: Optional[int] = None
    seq_slot: Optional[int] = None
    prev_seq_slot: Optional[int] = None
    is_context_init_state: bool = False
    is_last_context_chunk: bool = False
    is_generation_in_progress_state: bool = False
    is_generation_only_first_iteration: bool = False

    new_token: Optional[int] = None
    is_draft: bool = False
    draft_tokens: Optional[List[int]] = None
    num_accepted_draft_tokens: Optional[int] = None

    @property
    def reserves_draft_rows(self) -> bool:
        """Whether the bitmask layout reserves rows for this request's draft tokens, besides its own row.

        A context request (even a paused one that still carries placeholder drafts) owns one row only.
        """
        return not self.is_draft and self.is_generation_in_progress_state

    def require_matcher_init(self) -> bool:
        if self.guided_decoding_params is None:
            return False
        if self.is_draft:
            return False
        # The request is in the last chunk of a context forward step.
        return self.is_context_init_state and self.is_last_context_chunk

    def require_matcher_advance(self) -> bool:
        if self.guided_decoding_params is None:
            return False
        if self.is_draft:
            if self.is_context_init_state and self.is_last_context_chunk:
                return True
            if self.is_generation_in_progress_state:
                return True
            return False
        # The request is in a generation forward step.
        return self.is_generation_in_progress_state

    @classmethod
    def from_llm_request(cls, request: LlmRequest):
        return cls(
            guided_decoding_params=request.py_guided_decoding_params,
            request_id=request.py_request_id,
            seq_slot=request.py_seq_slot,
            prev_seq_slot=request.py_batch_idx,
            is_context_init_state=request.is_context_init_state,
            is_last_context_chunk=(request.is_context_init_state
                                   and request.is_last_context_chunk),
            is_generation_in_progress_state=request.
            is_generation_in_progress_state,
            is_generation_only_first_iteration=(
                request.llm_request_type
                == LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY
                and request.py_decoding_iter == 1
                and request.py_batch_idx is None),
            new_token=request.get_last_tokens(0),
            draft_tokens=request.py_draft_tokens,
            num_accepted_draft_tokens=request.py_num_accepted_draft_tokens)

    def cast_to_draft(self) -> None:
        self.is_draft = True
        self.draft_tokens = []


@dataclass(slots=True)
class GuidedRequests:
    requests: List[GuidedRequest]
    num_contexts: int
    num_generations: int
    max_num_draft_tokens: int
    # Number given by CapturableGuidedDecoder.add_batch to the batch it hands
    # to its host functions; 0 for a batch that never went through it.
    batch_id: int = 0

    @classmethod
    def from_scheduled_requests(cls,
                                scheduled_requests: ScheduledRequests,
                                max_num_draft_tokens: int = 0):
        requests = [
            GuidedRequest.from_llm_request(req)
            for req in scheduled_requests.all_requests()
        ]
        return cls(requests,
                   num_contexts=scheduled_requests.num_context_requests,
                   num_generations=scheduled_requests.num_generation_requests,
                   max_num_draft_tokens=max_num_draft_tokens)

    @property
    def num_bitmask_tokens(self) -> int:
        if self.requests[0].is_draft:
            return len(self.requests)
        else:
            return self.num_contexts + self.num_generations * (
                self.max_num_draft_tokens + 1)

    def valid_requests_with_offsets(
            self) -> Iterable[Tuple[GuidedRequest, int]]:
        offset: int = 0
        for req in self.requests:
            if req.guided_decoding_params is not None and req.seq_slot is not None:
                yield req, offset
            offset += 1
            if req.reserves_draft_rows:
                offset += self.max_num_draft_tokens

    def valid_requests(self) -> Iterable[GuidedRequest]:
        for req in self.requests:
            if req.guided_decoding_params is not None and req.seq_slot is not None:
                yield req

    def __iter__(self) -> Iterable[GuidedRequest]:
        return iter(self.requests)

    def __len__(self) -> int:
        return len(self.requests)


def _local_ranks() -> int:
    """Ranks of this node, from the launcher's environment.

    Deliberately not ``local_mpi_size()``: that is a lazy MPI collective, and the guided decoder is only created on
    the last pipeline stage, so asking MPI here would hang a pipeline-parallel start-up.
    """
    for name in ("OMPI_COMM_WORLD_LOCAL_SIZE", "MPI_LOCALNRANKS",
                 "LOCAL_WORLD_SIZE"):
        try:
            return max(1, int(os.environ[name]))
        except (KeyError, ValueError):
            continue
    return 1


def _build_threads() -> int:
    """Most threads one native batch fill may use: at most 16, and at most the CPUs this process may run on
    (the affinity mask, which also honors cgroup cpusets) divided among the ranks of the node, as every rank
    fills its own bitmask. It never calls into MPI.
    """
    try:
        usable = len(os.sched_getaffinity(0))
    except AttributeError:  # not available on every platform
        usable = os.cpu_count() or 1
    return max(1, min(16, usable // _local_ranks()))


def _reserved_runs(items: List[Tuple[GuidedRequest, int]],
                   requests: GuidedRequests) -> List[Tuple[int, int]]:
    """The rows reserved for the guided requests of a batch, merged into runs of adjacent rows."""
    runs: List[Tuple[int, int]] = []
    for req, offset in items:
        stop = offset + 1 + (requests.max_num_draft_tokens
                             if req.reserves_draft_rows else 0)
        if runs and runs[-1][1] >= offset:
            runs[-1] = (runs[-1][0], max(runs[-1][1], stop))
        else:
            runs.append((offset, stop))
    return runs


class _RankSplit:
    """Experimental: split the bitmask fills of one batch across the tensor-parallel ranks of one node.

    Every rank advances all matchers (cheap) but fills only the rows with ``row % size == rank`` into a
    shared-memory bitmask; after all ranks have published, each rank copies the full bitmask into its own
    pinned buffer. Ready and done counters live in the same segment.

    Every rank must reach the same outcome for a batch, because the executor fails a request on each rank on its own
    and the next schedules must stay equal across the ranks. So no rank decides anything alone: a wait has no deadline
    (a slow peer only delays the batch; a warning is logged every ``timeout_s``; a dead peer hangs the rank like the
    forward's own collectives, unless the optional ``hard_limit_s`` is set, which raises instead). A request that fails
    on one rank is recorded in the shared segment (one word per slot, set to the number of the batch), and every rank
    fails exactly the requests whose word carries the batch. Every row owner also tags the row it fills with the
    number of the batch (``2 * batch`` for a filled row, ``2 * batch + 1`` for a failed one), so a reader can tell a
    current result from a stale one.
    """

    STRIDE = 8  # int64 slots between two ranks' counters (one cache line)

    def __init__(self,
                 rank: int,
                 size: int,
                 rows: int,
                 row_words: int,
                 timeout_s: float = 30.0,
                 slots: Optional[int] = None,
                 hard_limit_s: Optional[float] = None) -> None:
        import threading
        from multiprocessing import shared_memory

        from tensorrt_llm._utils import mpi_allgather, mpi_broadcast
        self.rank, self.size, self.rows, self.timeout_s = rank, size, rows, timeout_s
        self.hard_limit_s = hard_limit_s  # None: wait for the peers as long as it takes
        self.slots = rows if slots is None else slots
        ctrl = -(
            -(2 * size * self.STRIDE * 8 + rows * 8 + self.slots * 8 +
              size * self.slots * 8) // 4096
        ) * 4096  # counters, then one int64 tag per row, one failure word per slot, one row count per rank and slot
        total = ctrl + rows * row_words * 4
        # rank 0 creates the segment first, then tells the others its name
        name = None
        if rank == 0:
            name = f"trtllm_gd_{os.getpid()}_{time.time_ns()}"
            self._shm = shared_memory.SharedMemory(name=name,
                                                   create=True,
                                                   size=total)
        name = mpi_broadcast(name, root=0)
        if rank != 0:
            self._shm = shared_memory.SharedMemory(name=name)
            # Rank 0 owns and unlinks the segment; without this the attaching ranks' resource tracker warns about a
            # leaked segment at exit.
            from multiprocessing import resource_tracker

            # `_name` is the segment name with its leading slash; typeshed does not declare it.
            resource_tracker.unregister(getattr(self._shm, "_name"),
                                        "shared_memory")
        mpi_allgather(None)  # every rank attached
        if rank == 0:
            # ranks attached; the name can go away now, the mapping stays valid
            try:
                self._shm.unlink()
            except FileNotFoundError:
                pass
        import numpy as np
        self._ctr = np.ndarray((2 * size * self.STRIDE, ),
                               dtype=np.int64,
                               buffer=self._shm.buf,
                               offset=0)
        self.err = np.ndarray((rows, ),
                              dtype=np.int64,
                              buffer=self._shm.buf,
                              offset=2 * size * self.STRIDE * 8)
        self.slot_err = np.ndarray((self.slots, ),
                                   dtype=np.int64,
                                   buffer=self._shm.buf,
                                   offset=2 * size * self.STRIDE * 8 + rows * 8)
        self.slot_rows = np.ndarray(
            (size, self.slots),
            dtype=np.int64,
            buffer=self._shm.buf,
            offset=2 * size * self.STRIDE * 8 + rows * 8 + self.slots * 8)
        self.buf = torch.frombuffer(self._shm.buf,
                                    dtype=torch.int32,
                                    count=rows * row_words,
                                    offset=ctrl).view(rows, row_words)
        self._lock = threading.Lock()
        self._n = 0
        self._done_base = size * self.STRIDE
        if rank == 0:
            self._ctr[:] = 0
            self.err[:] = 0
            self.slot_err[:] = 0
            self.slot_rows[:] = 0
        mpi_allgather(None)  # counters zeroed before anyone starts

    def _fence(self) -> None:
        # lock/unlock gives the full memory barrier that plain stores into shared memory lack on weakly ordered CPUs
        with self._lock:
            pass

    def _wait(self, base: int, target: int, what: str) -> None:
        start = time.monotonic()
        next_warning = start + self.timeout_s
        while True:
            if all(self._ctr[base + r * self.STRIDE] >= target
                   for r in range(self.size)):
                self._fence()
                return
            now = time.monotonic()
            if self.hard_limit_s is not None and now - start > self.hard_limit_s:
                raise TimeoutError(
                    f"Guided decoder rank split: waited {now - start:.0f}s {what}; giving up (hard limit)"
                )
            if now >= next_warning:
                missing = [
                    r for r in range(self.size)
                    if self._ctr[base + r * self.STRIDE] < target
                ]
                logger.warning(
                    f"Guided decoder rank split: rank {self.rank} has waited {now - start:.0f}s {what}, "
                    f"still waiting for ranks {missing}")
                next_warning += self.timeout_s
            time.sleep(2e-5)

    def begin(self) -> None:
        """Wait until every rank has finished reading the previous batch's shared rows."""
        self._wait(self._done_base, self._n,
                   "for the other ranks to finish the previous batch")

    def publish_and_wait(self) -> None:
        self._n += 1
        self._fence()
        self._ctr[self.rank * self.STRIDE] = self._n
        self._wait(0, self._n, "for the other ranks' bitmask rows")

    @property
    def batch_tag(self) -> int:
        """The tag the row owners write for the batch being built, which is not published yet."""
        return 2 * (self._n + 1)

    def fail_slot(self, slot: int) -> None:
        """Record that this rank fails the request of ``slot`` in the batch being built (call after ``begin``)."""
        self.slot_err[slot] = self.batch_tag

    def slot_failed(self, slot: int, tag: int) -> bool:
        """Whether any rank failed the request of ``slot`` in the batch with this tag (read after the exchange)."""
        return int(self.slot_err[slot]) == tag

    def set_rows(self, slot: int, count: int) -> None:
        """Say how many rows this rank built for the request of ``slot`` in the batch being built (call before
        ``publish_and_wait``)."""
        self.slot_rows[self.rank, slot] = (self.batch_tag << 20) | count

    def rows_agree(self, slot: int) -> bool:
        """Whether every rank built as many rows for the request of ``slot`` in this batch (read after the exchange)."""
        words = self.slot_rows[:, slot]
        return bool((words == words[0]).all())

    def mark_done(self) -> None:
        self._fence()
        self._ctr[self._done_base + self.rank * self.STRIDE] = self._n

    def owns(self, row: int) -> bool:
        return row % self.size == self.rank


# Python work per row of the native batch build besides the matcher copy: arguments of the call, checks of the copy
# (measured on aarch64).
_NATIVE_ROW_PYTHON_S = 6e-6
# The shortest estimated serial time of the rest of a step for which a matcher copy is timed (once per step), as
# copying a matcher that has accepted thousands of tokens costs about a millisecond.
_NATIVE_MIN_S = 4e-3
# Safety net: an escalated build that took as long as its estimated serial time did not pay. Two in a row suppress
# escalation for this many builds, doubling after each further failure up to the maximum, and a paying build resets it.
_NATIVE_COOLDOWN_MIN = 32
_NATIVE_COOLDOWN_MAX = 1024


@dataclass(slots=True)
class _RowJob:
    """A request whose bitmask rows are being filled: its matcher is advanced to the state of its next row."""
    req: GuidedRequest
    offset: int
    slot: int
    matcher: GrammarMatcher
    draft_tokens: List[int]


class GuidedDecoder:
    bitmask_dtype = torch.int32
    token_mask_dtype = torch.int32
    _supports_rank_split: bool = False

    def __init__(self,
                 guided_decoding_config: GuidedDecodingConfig,
                 max_num_sequences: int,
                 vocab_size_padded: int,
                 max_num_draft_tokens: int = 0,
                 rank: int = 0,
                 llguidance_tokenizer: Optional[llguidance.LLTokenizer] = None,
                 llguidance_json_schema_lark: Optional[Callable[[str],
                                                                str]] = None,
                 rank_split: Optional[Tuple[int, int]] = None,
                 native_batch_fill: bool = False):
        self.guided_decoding_backend = guided_decoding_config.backend
        self.max_num_sequences = max_num_sequences
        self.vocab_size_padded = vocab_size_padded
        self.max_num_draft_tokens = max_num_draft_tokens
        self.rank = rank

        if self.guided_decoding_backend == GuidedDecodingConfig.GuidedDecodingBackend.XGRAMMAR:
            self.grammar_matcher_factory = XGrammarMatcherFactory(
                guided_decoding_config,
                vocab_size_padded,
                max_num_draft_tokens=max_num_draft_tokens)
        elif self.guided_decoding_backend == GuidedDecodingConfig.GuidedDecodingBackend.LLGUIDANCE:
            self.grammar_matcher_factory = LLGuidanceMatcherFactory(
                guided_decoding_config,
                vocab_size_padded,
                tokenizer=llguidance_tokenizer,
                json_schema_lark=llguidance_json_schema_lark)
        else:
            raise ValueError(
                f"Invalid guided decoding backend: {self.guided_decoding_backend}"
            )
        logger.info(
            f"Guided decoder initialized with backend: {self.guided_decoding_backend}"
        )
        self.grammar_matchers: List[
            Optional[GrammarMatcher]] = [None] * self.max_num_sequences

        self.bitmask = torch.empty(self.max_num_sequences *
                                   (self.max_num_draft_tokens + 1),
                                   self.bitmask_size,
                                   dtype=self.bitmask_dtype,
                                   device='cuda')
        self.bitmask_host = torch.empty_like(self.bitmask,
                                             device='cpu',
                                             pin_memory=prefer_pinned())
        self.token_mask = torch.empty(self.max_num_sequences *
                                      (self.max_num_draft_tokens + 1),
                                      dtype=self.token_mask_dtype,
                                      device='cuda')
        self.token_mask_host = torch.empty_like(self.token_mask,
                                                device='cpu',
                                                pin_memory=prefer_pinned())

        # The number of tokens accepted by the grammar matcher in a build step.
        self.num_advanced_tokens: List[int] = [0] * self.max_num_sequences
        # The number of tokens with filled bitmask in a build step.
        self.num_guided_tokens: List[int] = [0] * self.max_num_sequences
        # The accumulated number of tokens accepted by the grammar matcher in a drafting loop.
        self.num_advanced_draft_tokens: List[int] = [0] * self.max_num_sequences
        # Whether is guided drafting is terminated because of unacceptable drafted tokens.
        self.is_draft_terminated: List[bool] = [False] * self.max_num_sequences

        self.requests: Optional[GuidedRequests] = None
        # (request_id, error_msg) of disagg gen requests whose grammar matcher
        # failed to initialize; reported by the next build. Every
        # init_disagg_gen_requests call must be followed by a build on the
        # same batch before the next init: init resets this list, so an init
        # that ran twice (a retry, a second microbatch) would drop failures.
        self.init_failed_requests: List[Tuple[int, str]] = []

        self.stream = torch.cuda.Stream()
        self.token_event = torch.cuda.Event()
        self.bitmask_event = host_completion_event("result")

        # The requests of a step are built one after another, and the rows of one request in order, as a row needs
        # the matcher after the previous row's token. When the rest of the step is estimated to take long enough
        # (see _native_plan), it is handed to the grammar library's own multi-threaded batch fill instead, but only
        # if `native_batch_fill` allows it (the executor creator sets it for DSpark).
        self._native_batch_fill = native_batch_fill
        self._max_native_threads = _build_threads()
        # Safety net, see _native_escalation_done: builds left in which escalation is suppressed, the length of the
        # next such cooldown, and the number of escalated builds in a row that did not pay.
        self._native_cooldown = 0
        self._native_backoff = _NATIVE_COOLDOWN_MIN
        self._native_losses = 0
        # whether this build may escalate (and so times its rows)
        self._native_active = False
        # time spent filling rows one by one in this step, how many rows that were, the slowest of them, and of how
        # many requests
        self._fill_s = 0.0
        self._fill_rows = 0
        self._fill_max_s = 0.0
        self._fill_requests = 0
        # the matcher of the last of those requests
        self._last_matcher: Optional[GrammarMatcher] = None
        # the time to copy that matcher, once timed in this step
        self._fork_s: Optional[float] = None
        # estimate again once the one-by-one fill time has passed this
        self._next_estimate_s = 0.0
        self._filled_rows: List[List[int]] = [
            [] for _ in range(self.max_num_sequences)
        ]
        # Experimental: fill only this rank's share of the rows and take the others' rows from shared memory.
        self._split: Optional[_RankSplit] = None
        self._scratch_row = torch.zeros((1, math.ceil(vocab_size_padded / 32)),
                                        dtype=self.bitmask_dtype)
        self._split_batch = False  # whether the batch being built is split across the ranks
        if (rank_split is not None and rank_split[1] > 1
                and self._supports_rank_split):
            from tensorrt_llm._utils import global_mpi_size
            if global_mpi_size() == rank_split[1]:
                self._split = _RankSplit(rank_split[0],
                                         rank_split[1],
                                         self.bitmask_host.shape[0],
                                         self.bitmask_host.shape[1],
                                         slots=self.max_num_sequences)
                logger.info(
                    f"Guided decoder: bitmask fills split across {rank_split[1]} ranks (rank {rank_split[0]})"
                )
            else:
                raise ValueError(
                    "guided_decoding_rank_split needs every rank of the job to be a tensor parallel rank: the job has "
                    f"{global_mpi_size()} ranks, not the {rank_split[1]} tensor parallel ranks"
                )

    def close(self) -> None:
        """Release what the matcher factory keeps between builds (threads of the native batch fill)."""
        self.grammar_matcher_factory.close()

    @property
    def _split_rows(self) -> _RankSplit:
        """The rank split, for code that only runs during a split batch (``_split_batch`` is set)."""
        assert self._split is not None
        return self._split

    @property
    def _fill_buf(self) -> torch.Tensor:
        """The bitmask the rows are filled into: the shared buffer while a split build runs, else the host bitmask."""
        return self._split_rows.buf if self._split_batch else self.bitmask_host

    @property
    def bitmask_size(self) -> int:
        return math.ceil(self.vocab_size_padded / 32)

    def _build(self, requests: GuidedRequests) -> List[Tuple[int, str]]:
        """Build the bitmask for requests with guided decoding enabled.

        Specifically, this method:
        - build and advance the grammar matcher for context and generation requests, respectively;
        - call the grammar matcher to fill the bitmask on CPU;
        - asynchronously copy the bitmask to GPU.

        The rows are checked for a dead end in one pass after all of them are filled.
        """
        failed_requests = self.init_failed_requests
        self.init_failed_requests = []
        self.token_mask_host[:requests.num_bitmask_tokens].fill_(0)
        # Every rank sees the same batch, so all of them skip the exchange together when no request is guided.
        self._split_batch = (self._split is not None
                             and any(True for _ in requests.valid_requests()))
        items = list(requests.valid_requests_with_offsets())
        if self._split_batch:
            failed_requests = self._build_split(items, requests,
                                                failed_requests)
        else:
            failed_requests.extend(self._build_items(items, requests))
        failed_requests.extend(self._validate_filled_rows(items))
        return failed_requests

    def _build_items(self, items: List[Tuple[GuidedRequest, int]],
                     requests: GuidedRequests) -> List[Tuple[int, str]]:
        """Advance the matchers and fill the bitmask rows of the batch; returns the failures found here."""
        build_failures: List[Tuple[int, Tuple[int, str]]] = []
        cost = self.grammar_matcher_factory.batch_thread_cost_s
        self._fill_s = 0.0
        self._fill_rows = 0
        self._fill_max_s = 0.0
        self._fill_requests = 0
        self._fork_s = None
        self._native_active = (self._native_batch_fill and cost is not None
                               and self._native_cooldown == 0)
        if self._native_cooldown > 0:
            self._native_cooldown -= 1
        self._next_estimate_s = 10 * cost if self._native_active else math.inf
        for k, (req, offset) in enumerate(items):
            if self._fill_s >= self._next_estimate_s:
                threads, serial_s = self._native_plan(len(items) - k)
                if threads:
                    start = self._clock()
                    ok = self._build_native(items[k:], requests, build_failures,
                                            threads)
                    self._native_escalation_done(
                        ok, ok and self._clock() - start < serial_s)
                    break
                self._next_estimate_s = 1.5 * self._fill_s
            self._build_request(req, offset, requests, build_failures)
        # Failures are reported in request order, as a serial build finds them.
        return [f for _, f in sorted(build_failures)]

    def _build_split(
            self, items: List[Tuple[GuidedRequest,
                                    int]], requests: GuidedRequests,
            failed_requests: List[Tuple[int, str]]) -> List[Tuple[int, str]]:
        """Build a batch whose rows are split across the ranks; every rank returns the same failed requests.

        The build is wrapped as a whole: whatever happens on this rank, it still publishes, waits for the others and
        marks the batch done, or the peers would wait for it for good. A request this rank fails is recorded in the
        shared segment (``fail_slot``) before the exchange, so every rank fails it, whichever rank found the error.
        """
        sp = self._split_rows
        sp.begin(
        )  # no write to the shared segment before every rank has read the previous batch
        try:
            for req, _ in items:  # failed at init (matcher creation) on this rank, reported by this batch's build
                if any(rid == req.request_id for rid, _ in failed_requests):
                    sp.fail_slot(req.seq_slot)
            try:
                failed_requests.extend(self._build_items(items, requests))
            except Exception as e:  # nothing the build can do on a rank may keep that rank from the exchange
                logger.error(
                    f"Guided decoder: the split build failed on this rank: {e!r}"
                )
                for req, _ in items:
                    self._disable_rows(req)
                    sp.fail_slot(req.seq_slot)
                    failed_requests.append(
                        (req.request_id, f"Guided decoding error: {e}"))
            reported = {rid for rid, _ in failed_requests}
            failed_requests.extend(
                f for f in self._exchange_rows(items, requests)
                if f[0] not in reported)
        finally:
            # after the reads of the exchange, also after a failure, or the peers' next batch would wait for it
            sp.mark_done()
        return failed_requests

    def _disable_rows(self, req: GuidedRequest) -> None:
        """Stop guiding a failed request: no row of it stays enabled and the rollback pass skips it."""
        self._disable_slot(req.seq_slot)

    def _disable_slot(self, slot: int) -> None:
        for row in self._filled_rows[slot]:
            self.token_mask_host[row] = 0
        self._filled_rows[slot] = []
        self.num_advanced_tokens[slot] = 0

    def _exchange_rows(self, items: List[Tuple[GuidedRequest, int]],
                       requests: GuidedRequests) -> List[Tuple[int, str]]:
        """Publish this rank's rows, wait for the others', copy all rows into the pinned host bitmask and return the
        requests that failed on any rank (the same on every rank: it reads shared words only)."""
        sp = self._split_rows
        tag = sp.batch_tag  # the tag of this batch, before publishing advances the counter
        failures: List[Tuple[int, str]] = []
        with nvtx_range_debug("Guided.exchange_rows"):
            for req, _ in items:
                sp.set_rows(req.seq_slot, len(self._filled_rows[req.seq_slot]))
            sp.publish_and_wait()
            # Only the rows reserved for guided requests were filled; the others stay as they are (their token mask
            # is 0, so the kernel skips them).
            for start, stop in _reserved_runs(items, requests):
                self.bitmask_host[start:stop].copy_(sp.buf[start:stop])
            for req, _ in items:
                # A rank that failed the request before or while filling its rows says so in the slot's word. Each row
                # owner tagged its rows with this batch: a tag of an earlier batch means the owner never filled the
                # row, so the row is stale.
                tags = [int(sp.err[r]) for r in self._filled_rows[req.seq_slot]]
                if sp.slot_failed(req.seq_slot, tag):
                    message = "the request failed on a rank"
                elif not sp.rows_agree(req.seq_slot):
                    message = "the ranks built different rows"
                elif any(t not in (tag, tag + 1) for t in tags):
                    message = "a rank did not deliver a bitmask row"
                elif any(t == tag + 1 for t in tags):
                    message = "failed to fill a bitmask row"
                else:
                    continue
                self._disable_rows(req)
                failures.append(
                    (req.request_id, f"Guided decoding error: {message}"))
        return failures

    def _validate_filled_rows(
            self, items: List[Tuple[GuidedRequest,
                                    int]]) -> List[Tuple[int, str]]:
        """Dead-end check of every row filled by the build, in one pass.

        A row without any valid token is a grammar state with no continuation:
        a dead-end first row fails a target request and terminates guided
        drafting of a draft request; a dead-end draft row stops guiding at
        that row.
        """
        with nvtx_range_debug("Guided.validate_rows"):
            # The filled rows of a request are adjacent, starting at its offset; merge those of adjacent requests, and
            # check each run in place (a view, no copy), so unguided rows between guided requests cost nothing.
            runs: List[Tuple[int, int]] = []
            for req, _ in items:
                rows = self._filled_rows[req.seq_slot]
                if not rows:
                    continue
                if runs and runs[-1][1] >= rows[0]:
                    runs[-1] = (runs[-1][0], max(runs[-1][1], rows[-1] + 1))
                else:
                    runs.append((rows[0], rows[-1] + 1))
            if not runs:
                return []
            bitmask = self.bitmask_host.numpy()
            ok: Dict[int, bool] = {}
            for start, stop in runs:
                ok.update(
                    zip(
                        range(start, stop),
                        rows_have_valid_token(bitmask[start:stop],
                                              self.vocab_size_padded)))
        failures: List[Tuple[int, str]] = []
        for req, offset in items:
            slot = req.seq_slot
            rows = self._filled_rows[slot]
            bad = next((j for j, row in enumerate(rows) if not ok[row]), None)
            if bad is None:
                continue
            for row in rows[bad:]:
                self.token_mask_host[row] = 0
            self.num_guided_tokens[slot] = bad
            if bad > 0:
                # The loop stops at a dead end only when the matcher refuses
                # the next draft token; undo any advance past the dead-end row
                # (new_token plus the draft tokens up to row `bad`).
                extra = self.num_advanced_tokens[slot] - (1 + bad)
                if extra > 0:
                    self.grammar_matchers[slot].rollback(extra)
                    self.num_advanced_tokens[slot] -= extra
                continue
            if req.is_draft:
                self.is_draft_terminated[slot] = True
                continue
            # The request is about to be terminated, so exclude it from the
            # rollback pass.
            self.num_advanced_tokens[slot] = 0
            error_msg = (
                f"Guided decoding error: Request {req.request_id} at slot "
                f"{slot} reached a grammar state with no valid token.")
            logger.error(
                f"Request {req.request_id} at slot {slot} failed during guided decoding: {error_msg}"
            )
            failures.append((req.request_id, error_msg))
        return failures

    def _start_request(
            self, req: GuidedRequest, offset: int, requests: GuidedRequests,
            failures: List[Tuple[int, Tuple[int, str]]]) -> Optional[_RowJob]:
        """Create or advance the matcher of one request to the state of its first row.

        Returns the job that fills the request's rows, or None when it has none (or failed, which is recorded).
        """
        slot = req.seq_slot
        try:
            self.num_advanced_tokens[slot] = 0
            self.num_guided_tokens[slot] = 0
            self._filled_rows[slot] = []

            matcher_init: bool = req.require_matcher_init()
            matcher_advance: bool = req.require_matcher_advance()
            if not (matcher_init or matcher_advance):
                return None

            matcher = self.grammar_matchers[slot]
            if matcher_init:
                with nvtx_range_debug("Guided.matcher_create"):
                    matcher = self.grammar_matcher_factory.create(
                        req.guided_decoding_params)
                self.grammar_matchers[slot] = matcher

            if matcher_advance:
                matcher = self.grammar_matchers[slot]
                # The last new token must be acceptable unless the matcher is terminated or None:
                # 1. For the main model loop, when overlap scheduler is enabled, the matcher may have accepted the EOS token in the draft tokens at the previous iteration.
                # 2. For the draft model loop, the matcher may have accepted the EOS token at the previous drafting iteration.
                # 3. The matcher can be None if there was an error during its creation.
                if matcher is None or matcher.is_terminated(
                ) or self.is_draft_terminated[slot]:
                    return None
                accepted = matcher.accept_token(req.new_token)
                if not accepted:
                    if req.is_draft:
                        self.is_draft_terminated[slot] = True
                        logger.debug(
                            f"Draft request {req.request_id} at slot {slot} failed to accept last new token: {req.new_token}."
                        )
                        return None
                    raise ValueError(
                        f"Request {req.request_id} at slot {slot} failed to accept last new token: {req.new_token}."
                    )

            assert matcher is not None  # created, or advanced above
            self.num_advanced_tokens[slot] += 1
            if matcher.is_terminated():
                self._finish_request(req)
                return None
            # Bound by the layout's draft length: the new_tokens buffer always holds the static max, but only
            # `max_num_draft_tokens` slots are reserved this iteration.
            draft_tokens = (req.draft_tokens[:requests.max_num_draft_tokens]
                            if req.reserves_draft_rows else [])
            return _RowJob(req, offset, slot, matcher, draft_tokens)
        except Exception as e:
            self._fail_request(req, offset, e, failures)
            return None

    def _finish_request(self, req: GuidedRequest) -> None:
        """The matcher of a request has no row left to fill."""
        if req.is_draft:
            assert len(req.draft_tokens) == 0
            self.num_advanced_draft_tokens[
                req.seq_slot] += self.num_advanced_tokens[req.seq_slot]

    def _fail_request(self, req: GuidedRequest, offset: int, e: Exception,
                      failures: List[Tuple[int, Tuple[int, str]]]) -> None:
        """The request fails on every rank: leave none of its rows enabled and nothing to roll back, whatever row
        the failure came after."""
        error_msg = f"Guided decoding error: {str(e)}"
        logger.error(
            f"Request {req.request_id} at slot {req.seq_slot} failed during guided decoding: {error_msg}"
        )
        self._disable_rows(req)
        if self._split_batch:
            # and tell the other ranks: they report it from the shared word
            self._split_rows.fail_slot(req.seq_slot)
        failures.append((offset, (req.request_id, error_msg)))

    def _mark_filled(self, job: _RowJob, row: int) -> None:
        self._filled_rows[job.slot].append(row)
        self.token_mask_host[row] = 1
        self.num_guided_tokens[job.slot] += 1

    def _build_request(self, req: GuidedRequest, offset: int,
                       requests: GuidedRequests,
                       failures: List[Tuple[int, Tuple[int, str]]]) -> None:
        """Build the bitmask rows of one request, one after another: fill the row, accept the next draft token, ..."""
        job = self._start_request(req, offset, requests, failures)
        if job is None:
            return
        self._build_job(job, failures)

    def _build_job(self, job: _RowJob,
                   failures: List[Tuple[int, Tuple[int, str]]]) -> None:
        """Fill the rows of a started request one after another."""
        req, offset = job.req, job.offset
        self._last_matcher = job.matcher
        try:
            row = offset
            while True:
                if self._split_batch:
                    if self._native_active:
                        start = time.perf_counter()
                        if self._fill_split_row(job, row):
                            fill_s = time.perf_counter() - start
                            self._fill_s += fill_s
                            self._fill_rows += 1
                            if fill_s > self._fill_max_s:
                                self._fill_max_s = fill_s
                    else:
                        self._fill_split_row(job, row)
                elif not self._native_active:
                    job.matcher.fill_next_token_bitmask(self.bitmask_host, row)
                else:
                    start = time.perf_counter()
                    job.matcher.fill_next_token_bitmask(self.bitmask_host, row)
                    fill_s = time.perf_counter() - start
                    self._fill_s += fill_s
                    self._fill_rows += 1
                    if fill_s > self._fill_max_s:
                        self._fill_max_s = fill_s
                self._mark_filled(job, row)
                i = row - offset
                if i >= len(job.draft_tokens) or not job.matcher.accept_token(
                        job.draft_tokens[i]):
                    break
                self.num_advanced_tokens[job.slot] += 1
                if job.matcher.is_terminated():
                    break
                row += 1
            self._finish_request(req)
        except Exception as e:
            self._fail_request(req, offset, e, failures)
        self._fill_requests += 1

    def _native_plan(self, rest: int) -> Tuple[int, float]:
        """Threads to build the next `rest` requests with the backend's native batch fill, or 0 to go on one by one,
        and the estimated serial time of those requests.

        The estimate is this step's own: the rows filled so far, their mean and slowest time, and their number per
        request give the serial time of the rest. The native fill spends a fixed time per thread and call (xgrammar
        starts its threads again on every call, ~35 us each) and a copy of the matcher per row (timed here on the
        last matcher, and only when the rest is worth handing over at all: it grows with the matcher's history) plus
        some Python, and takes at least as long as the slowest row. So cheap rows are never handed over, while a
        step of rows that cost milliseconds is. The native fill is used when it is estimated to take at most 60% of
        the serial time, with the best number of threads, and at least four rows per thread, which keeps a slow row
        from leaving the other threads idle.
        """
        thread_s = self.grammar_matcher_factory.batch_thread_cost_s
        if rest < 2 or self._fill_rows < 2 or self._last_matcher is None:
            return 0, 0.0
        rows = self._fill_rows / self._fill_requests * rest
        serial_s = self._fill_s / self._fill_rows * rows
        threads = min(self._max_native_threads,
                      int(rows) // 4,
                      max(2, round(math.sqrt(serial_s / thread_s))))
        if threads < 2:
            return 0, 0.0
        threads_s = thread_s * threads + max(serial_s / threads,
                                             self._fill_max_s)
        if threads_s >= 0.6 * serial_s or serial_s < _NATIVE_MIN_S:
            # not worth it even with free copies; timing a copy is only worth it for a long step
            return 0, serial_s
        if self._fork_s is None:
            try:
                start = time.perf_counter()
                self._last_matcher.fork()
                self._fork_s = time.perf_counter() - start
            except Exception:
                return 0, 0.0
        copy_s = rows * (self._fork_s + _NATIVE_ROW_PYTHON_S)
        if copy_s + threads_s < 0.6 * serial_s:
            return threads, serial_s
        return 0, serial_s

    def _native_escalation_done(self, ok: bool, paid: bool) -> None:
        """Safety net against an escalation that does not pay or fails, so that a workload that became easy again, or
        a problem of the native path, cannot go on degrading the build.

        An escalated build pays if it took less wall time than the serial time estimated for the requests it covered.
        Two builds in a row that did not pay (or one whose native call raised) suppress escalation for a cooldown of
        builds, which doubles each time up to a maximum; a paying build resets the count and the cooldown length.
        `ok` is False when the native path raised: that suppresses escalation at once.
        """
        if paid:
            self._native_losses = 0
            self._native_backoff = _NATIVE_COOLDOWN_MIN
            return
        self._native_losses += 1
        if self._native_losses >= 2 or not ok:
            self._native_losses = 0
            self._native_cooldown = self._native_backoff
            self._native_backoff = min(2 * self._native_backoff,
                                       _NATIVE_COOLDOWN_MAX)

    def _build_native(self, items: List[Tuple[GuidedRequest,
                                              int]], requests: GuidedRequests,
                      failures: List[Tuple[int, Tuple[int, str]]],
                      threads: int) -> bool:
        """Build the rows of these requests with the backend's native batch fill; False if the native path raised.

        Every row is filled on a copy of the request's matcher in the state of that row, so the rows of all requests
        are independent and the library spreads them over its threads. The matchers themselves are advanced through
        the accepted tokens as the serial build does, before the fill.
        """
        ok = True
        sp = self._split if self._split_batch else None
        tag = sp.batch_tag if sp else 0
        buf = self._fill_buf
        # (job, copies of the rows this rank fills, all rows of the request). In a split batch a rank advances every
        # request but copies and fills only the rows it owns; a failure goes through _fail_request, which tells the
        # other ranks, so every rank fails the request alike.
        jobs: List[Tuple[_RowJob, List[Tuple[GrammarMatcher, int]],
                         List[int]]] = []
        for req, offset in items:
            job = self._start_request(req, offset, requests, failures)
            if job is None:
                continue
            if job.matcher.fill_changes_state:
                # Its fill changes what the matcher accepts next, so every row is filled in order (on every rank).
                self._build_job(job, failures)
                continue
            rows = [offset]
            try:
                copies = []
                if sp is None or sp.owns(offset):
                    copies.append((job.matcher.fork(), offset))
                for i, tid in enumerate(job.draft_tokens, 1):
                    if not job.matcher.accept_token(tid):
                        break
                    self.num_advanced_tokens[job.slot] += 1
                    if job.matcher.is_terminated():
                        break
                    rows.append(offset + i)
                    if sp is None or sp.owns(offset + i):
                        copies.append((job.matcher.fork(), offset + i))
            except Exception as e:
                # the copy (or accepting a draft token) failed: the request fails as in the serial build
                ok = False
                self._fail_request(req, offset, e, failures)
                continue
            jobs.append((job, copies, rows))
        if not any(copies for _, copies, _ in jobs):
            for job, _, rows in jobs:  # nothing to fill here (or on this rank), but the rows still count
                for row in rows:
                    self._mark_filled(job, row)
                self._finish_request(job.req)
            return ok
        failed_jobs = set()
        try:
            with nvtx_range_debug("Guided.fill_batch"):
                self.grammar_matcher_factory.fill_next_token_bitmask_batch(
                    [m for _, copies, _ in jobs for m, _ in copies], buf,
                    [row for _, copies, _ in jobs
                     for _, row in copies], threads)
            if sp is not None:
                for _, copies, _ in jobs:
                    for _, row in copies:
                        sp.err[row] = tag
        except Exception as e:
            # A batch error does not say which matcher raised it. The rows are filled again one by one, which finds
            # the failing request (and fails only it).
            logger.warning(
                f"Native bitmask fill failed ({e}); filling the rows one by one"
            )
            ok = False
            for n, (job, copies, _) in enumerate(jobs):
                try:
                    for m, row in copies:
                        m.fill_next_token_bitmask(buf, row)
                        if sp is not None:
                            sp.err[row] = tag
                except Exception as e:
                    self._fail_request(job.req, job.offset, e, failures)
                    failed_jobs.add(n)
        for n, (job, _, rows) in enumerate(jobs):
            if n not in failed_jobs:
                for row in rows:
                    self._mark_filled(job, row)
                self._finish_request(job.req)
        return ok

    def _clock(self) -> float:
        return time.perf_counter()

    def _fill_split_row(self, job: _RowJob, row: int) -> bool:
        """Fill a row of a split batch into the shared bitmask if this rank owns it, and tag it for the others.

        A failed fill does not fail the request here: the tag makes the exchange fail it on every rank alike.
        """
        sp = self._split_rows
        if not sp.owns(row):
            if job.matcher.fill_changes_state:
                # The fill moves the matcher on (a token budget): do it on this rank too, into a scratch row that is
                # never published, so every rank accepts the same draft tokens.
                try:
                    job.matcher.fill_next_token_bitmask(self._scratch_row, 0)
                except Exception as e:
                    logger.error(
                        f"Request {job.req.request_id} at slot {job.slot} failed to fill a bitmask row: {e}"
                    )
                    sp.fail_slot(job.slot)
            return False  # another rank fills this row into the shared bitmask
        tag = sp.batch_tag
        try:
            with nvtx_range_debug("Guided.fill_row"):
                job.matcher.fill_next_token_bitmask(sp.buf, row)
            sp.err[row] = tag
        except Exception as e:
            logger.error(
                f"Request {job.req.request_id} at slot {job.slot} failed to fill a bitmask row: {e}"
            )
            sp.err[row] = tag + 1
            sp.fail_slot(job.slot)
        return True

    def _copy_bitmask(self,
                      requests: GuidedRequests,
                      num_bitmask_tokens: Optional[int] = None) -> None:
        if num_bitmask_tokens is None:
            num_bitmask_tokens = requests.num_bitmask_tokens
        self.bitmask[:num_bitmask_tokens].copy_(
            self.bitmask_host[:num_bitmask_tokens], non_blocking=True)
        self.token_mask[:num_bitmask_tokens].copy_(
            self.token_mask_host[:num_bitmask_tokens], non_blocking=True)

    @torch.inference_mode()
    def _apply_bitmask(self,
                       requests: GuidedRequests,
                       logits: torch.Tensor,
                       d2t: Optional[torch.Tensor] = None,
                       num_bitmask_tokens: Optional[int] = None) -> None:
        """Apply the bitmask to the corresponding logits for requests with guided decoding enabled.

        This method inplace modifies the logits tensor so that any tokens that violate the grammar constraints are masked out.
        """
        if num_bitmask_tokens is None:
            num_bitmask_tokens = requests.num_bitmask_tokens

        # In general, the logits passed to GuidedDecoder are complete in the vocabulary dimension.
        # In some special cases (e.g., MTP), the logits are sharded in the vocabulary dimension.
        vocab_size_padded = self.vocab_size_padded if d2t is None else d2t.size(
            0)
        assert vocab_size_padded % logits.size(1) == 0
        tp_size = vocab_size_padded // logits.size(1)
        assert self.bitmask_size % tp_size == 0
        tp_rank = self.rank % tp_size
        bitmask_start = tp_rank * self.bitmask_size // tp_size
        bitmask_end = bitmask_start + self.bitmask_size // tp_size

        if d2t is not None:
            d2t_start = tp_rank * vocab_size_padded // tp_size
            d2t_end = d2t_start + vocab_size_padded // tp_size
            d2t = d2t[d2t_start:d2t_end]

        torch.ops.trtllm.logits_bitmask(
            logits[:num_bitmask_tokens],
            self.bitmask[:num_bitmask_tokens, bitmask_start:bitmask_end],
            token_mask=self.token_mask[:num_bitmask_tokens],
            d2t=d2t)

    @nvtx_range("GuidedDecoder.add_batch")
    def add_batch(self,
                  scheduled_requests: ScheduledRequests,
                  runtime_draft_len: Optional[int] = None) -> None:
        num_draft_tokens = (self.max_num_draft_tokens
                            if runtime_draft_len is None else runtime_draft_len)
        self.requests = GuidedRequests.from_scheduled_requests(
            scheduled_requests, num_draft_tokens)

    @nvtx_range("GuideDecoder.build")
    def build(self) -> List[Tuple[int, str]]:
        return self._build(self.requests)

    @nvtx_range("GuideDecoder.copy_bitmask")
    def copy_bitmask(self, num_bitmask_tokens: Optional[int] = None) -> None:
        self._copy_bitmask(self.requests, num_bitmask_tokens=num_bitmask_tokens)

    @nvtx_range("GuidedDecoder.apply_bitmask")
    def apply_bitmask(self,
                      logits: torch.Tensor,
                      d2t: Optional[torch.Tensor] = None,
                      num_bitmask_tokens: Optional[int] = None) -> None:
        self._apply_bitmask(self.requests,
                            logits,
                            d2t=d2t,
                            num_bitmask_tokens=num_bitmask_tokens)

    def execute(self,
                logits: torch.Tensor,
                d2t: Optional[torch.Tensor] = None) -> List[Tuple[int, str]]:
        failed_requests = self.build()

        with torch.cuda.stream(self.stream):
            torch.cuda.current_stream().wait_event(self.token_event)
            self.copy_bitmask()
            self.bitmask_event.record()

        torch.cuda.current_stream().wait_event(self.bitmask_event)
        self.apply_bitmask(logits, d2t=d2t)
        self.token_event.record()

        return failed_requests

    def _rollback_rejected_tokens(self, requests: GuidedRequests) -> None:
        """Rollback the grammar matcher for rejected tokens.

        This method should be called:
        - after the verification (so that the accepted tokens are ready) and
        - before the first guided decoding build of the next drafting loop.
        """
        if self.max_num_draft_tokens <= 0:
            return

        for req in requests.valid_requests():
            slot = req.seq_slot
            if self.num_advanced_tokens[slot] <= 0:
                continue
            num_accepted_tokens = 1 + req.num_accepted_draft_tokens
            # Rollback the grammar matcher to the last accepted token.
            num_rollback_tokens = self.num_advanced_tokens[
                slot] - num_accepted_tokens
            # TODO: Make this an error response.
            if num_rollback_tokens < 0:
                raise ValueError(
                    f"Failed to rollback: num_advanced_tokens={self.num_advanced_tokens[slot]}, num_accepted_tokens={num_accepted_tokens}, num_rollback_tokens={num_rollback_tokens}"
                )
            self.grammar_matchers[slot].rollback(num_rollback_tokens)

    def _rollback_draft_tokens(self, requests: GuidedRequests) -> None:
        """Rollback the grammar matcher for draft tokens.

        This method should be called:
        - after the the drafting loop and
        - before the guided decoding build of the target model.
        """
        if self.max_num_draft_tokens <= 0:
            return

        for req in requests.valid_requests():
            slot = req.seq_slot
            if self.num_advanced_draft_tokens[slot] > 0:
                self.grammar_matchers[slot].rollback(
                    self.num_advanced_draft_tokens[slot])
            # Reset the drafting states.
            self.num_advanced_draft_tokens[slot] = 0
            self.is_draft_terminated[slot] = False

    @nvtx_range("GuidedDecoder.rollback_rejected_tokens")
    def rollback_rejected_tokens(self) -> None:
        self._rollback_rejected_tokens(self.requests)

    @nvtx_range("GuidedDecoder.rollback_draft_tokens")
    def rollback_draft_tokens(self) -> None:
        self._rollback_draft_tokens(self.requests)

    def _init_disagg_gen_requests(self, requests: GuidedRequests) -> None:
        """Initialize the grammar matchers for disagg gen requests.

        A request whose matcher cannot be created keeps no matcher and is
        reported as failed by the next build, like a context request whose
        matcher creation fails in build.
        """
        self.init_failed_requests = []
        for req in requests.valid_requests():
            if not req.is_generation_only_first_iteration:
                continue
            slot = req.seq_slot
            try:
                self.grammar_matchers[
                    slot] = self.grammar_matcher_factory.create(
                        req.guided_decoding_params)
            except Exception as e:
                self.grammar_matchers[slot] = None
                # Keep the rollback passes away from the missing matcher.
                self.num_advanced_tokens[slot] = 0
                self.num_advanced_draft_tokens[slot] = 0
                error_msg = f"Guided decoding error: {str(e)}"
                self.init_failed_requests.append((req.request_id, error_msg))
                logger.error(
                    f"Request {req.request_id} at slot {slot} failed during guided decoding: {error_msg}"
                )

    @nvtx_range("GuidedDecoder.init_disagg_gen_requests")
    def init_disagg_gen_requests(self) -> None:
        self._init_disagg_gen_requests(self.requests)


def _disable_torch_native_cuda_overrides() -> None:
    """Deregister PyTorch `torch._native` Python CUDA op overrides if present.

    PyTorch `torch._native` registers Python routers at the `CUDA` dispatch
    key, such as `aten::bmm`, `aten::scatter_add_`, and `aten::topk`.
    Their fallback calls `SafeKernelFunction::call` and `cuLaunchKernel` while
    holding the Python GIL.
    If a CUDA host function is pending and the launch queue fills, the launch
    thread spins while holding the GIL.
    The callback then waits forever to acquire the GIL.
    """
    try:
        from torch._native.registry import deregister_op_overrides
    except ImportError:
        return
    deregister_op_overrides(disable_dispatch_keys="CUDA")
    logger.info_once(
        "Disabled torch._native CUDA op overrides for CapturableGuidedDecoder; "
        "stock ATen CUDA kernels apply process-wide.",
        key="disable_torch_native_cuda_overrides",
    )


class CapturableGuidedDecoder(GuidedDecoder):
    _supports_rank_split = True

    def __init__(self,
                 guided_decoding_config: GuidedDecodingConfig,
                 max_num_sequences: int,
                 vocab_size_padded: int,
                 max_num_draft_tokens: int = 0,
                 rank: int = 0,
                 llguidance_tokenizer: Optional[llguidance.LLTokenizer] = None,
                 llguidance_json_schema_lark: Optional[Callable[[str],
                                                                str]] = None,
                 rank_split: Optional[Tuple[int, int]] = None,
                 native_batch_fill: bool = False):
        super().__init__(
            guided_decoding_config=guided_decoding_config,
            max_num_sequences=max_num_sequences,
            vocab_size_padded=vocab_size_padded,
            max_num_draft_tokens=max_num_draft_tokens,
            rank=rank,
            llguidance_tokenizer=llguidance_tokenizer,
            llguidance_json_schema_lark=llguidance_json_schema_lark,
            rank_split=rank_split,
            native_batch_fill=native_batch_fill)
        # self.requests should be accessed by normal host code;
        # self.requests_hostfunc should be accessed by hostfunc (CUDA callback).
        self.requests_hostfunc: Optional[GuidedRequests] = None
        self.queue = Queue()
        # The batches handed over through self.queue are numbered on the
        # host thread (GuidedRequests.batch_id), and the build host function
        # tags the failures it reports with that number; see
        # take_failed_requests.
        self._num_added_batches: int = 0
        self._failed_requests_queue: Queue = Queue()
        self._pending_failed_requests: List[Tuple[int, int, str]] = []
        # Whether the current forward runs guided decoding; set by add_batch.
        self.active = False
        # Drafts the tokens a JSON grammar forces next; see enable_jump_forward.
        self.jump_forward: Optional["GrammarJumpForward"] = None

        self.new_tokens = torch.empty(self.max_num_draft_tokens + 1,
                                      self.max_num_sequences,
                                      dtype=torch.int32,
                                      pin_memory=prefer_pinned())
        self.num_accepted_tokens = torch.empty(self.max_num_sequences,
                                               dtype=torch.int32,
                                               pin_memory=prefer_pinned())

        # torch.compile kernels are called with GIL being held;
        # this could cause deadlock with CUDA callback to Python code.
        # See: https://github.com/pytorch/pytorch/issues/163061
        torch.compiler.set_stance("force_eager")

        # Even in eager mode, a CUDA override can hold the GIL while a launch
        # waits for a guided callback that needs the GIL. This can deadlock
        # any model on a single rank. Disabling these overrides affects all
        # PyTorch callers in this process, including unconstrained requests.
        # Deregistration destroys the router libraries, so callers must build
        # this decoder before concurrent CUDA dispatch in the same process.
        # We run it here instead of at import to keep non-guided workloads fast.
        _disable_torch_native_cuda_overrides()

    def _drain_host_functions(self) -> None:
        """Wait until every host function enqueued by the caller has run.

        Each host function is a Python callback that must take the GIL. If one
        is still pending when the caller enters a native call that holds the
        GIL while waiting on device progress (e.g. a drafter's flash-attn
        forward, or the context-synchronizing lazy kernel-module load inside
        it), the rank deadlocks: the callback waits for the GIL, the native
        call waits for work only the callback can advance. The
        ``set_stance("force_eager")`` mitigation above covers only
        torch.compile kernels, not plain extension calls (pytorch#163061).

        ``bitmask_event`` is recorded on the side stream after every host
        function the callers enqueue, so synchronizing on it (which releases
        the GIL) guarantees they have all run. Host-side ordering only — the
        callers already order the bitmask consumer against the same event on
        the device. Skipped while capturing: a host wait is illegal there,
        and captured host nodes do not run until replay.
        """
        if not torch.cuda.is_current_stream_capturing():
            self.bitmask_event.synchronize()

    def reset_warmup_state(self) -> None:
        """Discard abandoned dummy batches after an eager warmup failure.

        Only call during warmup, with no live requests or graph capture. Wait
        on the stream itself: a failed forward may have enqueued callbacks
        without reaching the bitmask-event record. Once they finish, no
        callback can consume or overwrite the cleared request snapshots.
        Warmup dummies have no grammar matchers to roll back.
        """
        self.stream.synchronize()
        self.queue = Queue()
        self.requests = None
        self.requests_hostfunc = None

    def _skip_inactive(self) -> bool:
        """Return True if the current forward has no guided work.

        An inactive forward still waits for the host functions of a previously
        replayed graph, so the caller does not enter a GIL-holding call while
        they are pending. Capturing an inactive forward raises an error, since
        the graph would replay without guided decoding.
        """
        if self.active:
            return False
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Cannot capture a CUDA graph while guided decoding is "
                "inactive; pass is_cuda_graph=True to add_batch.")
        drain_captured_hostfuncs()
        return True

    @nvtx_range("GuidedDecoder.add_batch")
    def add_batch(self,
                  scheduled_requests: ScheduledRequests,
                  new_tokens: Optional[torch.Tensor] = None,
                  runtime_draft_len: Optional[int] = None,
                  is_cuda_graph: bool = False) -> None:
        # See GuidedDecoder.add_batch: the layout must follow the runtime draft
        # length so the captured graph's bitmask matches the target logits.
        num_draft_tokens = (self.max_num_draft_tokens
                            if runtime_draft_len is None else runtime_draft_len)
        self.requests = GuidedRequests.from_scheduled_requests(
            scheduled_requests, num_draft_tokens)
        # A CUDA graph replays its captured guided work for every batch, so
        # graph forwards stay active. An eager forward skips guided decoding
        # when no request is constrained.
        self.active = is_cuda_graph or any(self.requests.valid_requests())
        if not self.active:
            return
        if new_tokens is not None:
            self.new_tokens.copy_(new_tokens.squeeze(-1), non_blocking=True)
        self._hand_over_batch(has_new_tokens=new_tokens is not None)
        # self.token_event.record() should be called inside CUDA graph capturing;
        # currently, it is in DecoderInputPreparer.preprocess_inputs.

    def _hand_over_batch(self, has_new_tokens: bool) -> None:
        """Queue self.requests for the host functions under the next batch number."""
        self._num_added_batches += 1
        self.requests.batch_id = self._num_added_batches
        self.queue.put((self.requests, has_new_tokens))

    @hostfunc
    @nvtx_range("Guided.hostfunc.fetch_batch")
    def fetch_batch(self) -> None:
        # CUDA graph warmup calls model forward for multiple times for one prepared inputs
        if self.queue.empty():
            return
        self.requests_hostfunc, has_new_tokens = self.queue.get()
        if not has_new_tokens:
            return
        self._read_new_tokens(self.requests_hostfunc)

    def _read_new_tokens(self, requests: GuidedRequests) -> None:
        for req in requests.valid_requests():
            if req.prev_seq_slot is None:
                continue
            # A request still in its context phase has no sampled token yet:
            # its column of the buffer is stale, and its draft tokens would
            # reach the grammar matcher as garbage.
            if not req.is_generation_in_progress_state:
                continue
            req.new_token, *req.draft_tokens = self.new_tokens[:, req.
                                                               seq_slot].tolist(
                                                               )

    @hostfunc
    @nvtx_range("Guided.hostfunc.build")
    def build(self) -> None:
        requests = self.requests_hostfunc
        for request_id, error_msg in self._build(requests):
            self._failed_requests_queue.put(
                (requests.batch_id, request_id, error_msg))

    @property
    def last_added_batch_id(self) -> int:
        """Number of the batch most recently handed over by add_batch; 0 before the first."""
        return self._num_added_batches

    def take_failed_requests(self,
                             completed_batch_id: int) -> List[Tuple[int, str]]:
        """Return and clear the failures of the batches up to completed_batch_id.

        Called by the executor on the main thread once it has synchronized
        on the sampler event of that batch. The event is recorded after the
        batch's host functions on the same stream, so their failures have
        been queued by then. Failures of later batches stay pending: their
        host functions may still be running, and consuming them now would
        make the iteration in which a request fails depend on GPU progress,
        which differs between ranks.
        """
        pending = self._pending_failed_requests
        while True:
            try:
                pending.append(self._failed_requests_queue.get_nowait())
            except Empty:
                break
        taken = [(request_id, error_msg)
                 for batch_id, request_id, error_msg in pending
                 if batch_id <= completed_batch_id]
        self._pending_failed_requests = [
            failure for failure in pending if failure[0] > completed_batch_id
        ]
        return taken

    def execute(self,
                logits: torch.Tensor,
                d2t: Optional[torch.Tensor] = None) -> None:
        """Enqueue the guided decoding of one target step.

        Unlike GuidedDecoder.execute, this returns no failed requests: the
        build runs as a host function, and the executor collects its
        failures with take_failed_requests.
        """
        if self._skip_inactive():
            return
        with torch.cuda.stream(self.stream):
            torch.cuda.current_stream().wait_event(self.token_event)
            self.fetch_batch()
            self.init_disagg_gen_requests()
            self.build()
            self.copy_bitmask()
            self.bitmask_event.record()

        torch.cuda.current_stream().wait_event(self.bitmask_event)
        self.apply_bitmask(logits, d2t=d2t)

        self._drain_host_functions()

    @hostfunc
    @nvtx_range("Guided.hostfunc.rollback_rejected_tokens")
    def rollback_rejected_tokens(self) -> None:
        self._rollback_rejected_tokens(self.requests_hostfunc)

    @hostfunc
    @nvtx_range("Guided.hostfunc.rollback_draft_tokens")
    def rollback_draft_tokens(self) -> None:
        self._rollback_draft_tokens(self.requests_hostfunc)

    @hostfunc
    def init_disagg_gen_requests(self) -> None:
        self._init_disagg_gen_requests(self.requests_hostfunc)

    @nvtx_range("GuidedDecoder.add_draft_batch")
    def add_draft_batch(self,
                        new_tokens: torch.Tensor,
                        num_accepted_tokens: torch.Tensor,
                        draft_step: int = 0) -> None:
        if self._skip_inactive():
            return
        batch_size = len(self.requests)
        assert new_tokens.size(0) == batch_size
        self.new_tokens[0, :batch_size].copy_(new_tokens, non_blocking=True)
        if draft_step == 0:
            assert num_accepted_tokens.size(0) == batch_size
            self.num_accepted_tokens[:batch_size].copy_(num_accepted_tokens,
                                                        non_blocking=True)
        self.token_event.record()

    @hostfunc
    def fetch_draft_batch(self, draft_step: int = 0) -> None:
        batch_size = len(self.requests_hostfunc)
        new_tokens_list = self.new_tokens[0, :batch_size].tolist()
        num_accepted_tokens_list = None
        if draft_step == 0:
            num_accepted_tokens_list = self.num_accepted_tokens[:
                                                                batch_size].tolist(
                                                                )
        for i, req in enumerate(self.requests_hostfunc.requests):
            if req.guided_decoding_params is None or (slot :=
                                                      req.seq_slot) is None:
                continue
            req.new_token = new_tokens_list[i]
            if draft_step == 0:
                # When overlap scheduler is enabled, it is possible that
                # - The EOS token is in the draft tokens, and
                # - Some draft tokens after the EOS token are accepted by the target model.
                # These requests should be terminated at this executor iteration.
                req.num_accepted_draft_tokens = min(
                    num_accepted_tokens_list[i],
                    self.num_advanced_tokens[slot]) - 1
                assert not req.is_draft
                req.cast_to_draft()
            else:
                assert req.is_draft

    @nvtx_range("GuidedDecoder.add_accepted_batch")
    def add_accepted_batch(self, num_accepted_tokens: torch.Tensor) -> None:
        """Copy verification counts, including the bonus token, to the host.

        Args:
            num_accepted_tokens: Int32 tensor of shape [batch_size].
        """
        batch_size = len(self.requests)
        assert num_accepted_tokens.size(0) == batch_size
        self.num_accepted_tokens[:batch_size].copy_(num_accepted_tokens,
                                                    non_blocking=True)
        self.token_event.record()

    @hostfunc
    def fetch_accepted_batch(self) -> None:
        batch_size = len(self.requests_hostfunc)
        num_accepted_tokens_list = self.num_accepted_tokens[:batch_size].tolist(
        )
        for i, req in enumerate(self.requests_hostfunc.requests):
            if req.guided_decoding_params is None or (slot :=
                                                      req.seq_slot) is None:
                continue
            # Verification can accept tokens beyond a terminal draft token,
            # where the matcher stopped advancing (see fetch_draft_batch).
            req.num_accepted_draft_tokens = min(
                num_accepted_tokens_list[i], self.num_advanced_tokens[slot]) - 1

    def rollback_rejected_batch(self,
                                num_accepted_tokens: torch.Tensor) -> None:
        """Restore the accepted grammar prefix for drafters without a logits loop.

        Target masking advances matchers through the golden token and draft
        tokens. SA, DFlash and PARD do not call execute_draft_batch, which
        normally rolls back the rejected suffix before the next draft loop.

        Call after drafting kernels have been enqueued: these host callbacks
        need the GIL and must not precede native calls that synchronize the
        stream while holding it.

        Args:
            num_accepted_tokens: Int32 tensor of shape [batch_size], including
                the bonus token in each verification count.
        """
        if self._skip_inactive():
            return
        self.add_accepted_batch(num_accepted_tokens)
        with torch.cuda.stream(self.stream):
            torch.cuda.current_stream().wait_event(self.token_event)
            self.fetch_accepted_batch()
            self.rollback_rejected_tokens()
            # CUDA graph capture requires every forked stream to be joined.
            self.bitmask_event.record()
        torch.cuda.current_stream().wait_event(self.bitmask_event)
        self._drain_host_functions()

    def close(self) -> None:
        """Also stop the grammar compile threads of jump-forward drafting."""
        if self.jump_forward is not None:
            self.jump_forward.shutdown()
        super().close()

    def enable_jump_forward(self, encode: Callable[[str], List[int]]) -> bool:
        """Draft the tokens a JSON grammar forces next, for SA speculative decoding.

        See ``tensorrt_llm/_torch/speculative/grammar_jump_forward.py``.

        Args:
            encode: Tokenizes a string without adding special tokens.

        Returns:
            Whether jump-forward drafting is enabled; it needs the xgrammar backend.
        """
        if not isinstance(self.grammar_matcher_factory, XGrammarMatcherFactory):
            logger.warning("Grammar jump-forward drafting needs the xgrammar "
                           "guided decoding backend; it stays off.")
            return False
        from ..speculative.grammar_jump_forward import GrammarJumpForward
        self.jump_forward = GrammarJumpForward(
            self.grammar_matcher_factory.compiler,
            encode,
            max_num_sequences=self.max_num_sequences,
            max_draft_len=self.max_num_draft_tokens)
        return True

    def propose_jump_forward(self, next_draft_tokens: torch.Tensor,
                             accepted_tokens: torch.Tensor,
                             num_accepted_tokens: torch.Tensor) -> None:
        """Replace, in place, the drafts of requests whose grammar forces the next tokens.

        Call after rollback_rejected_batch of the same step, and also at steps
        without drafts so the drafter follows every committed token. Does
        nothing unless enable_jump_forward succeeded and the forward runs
        guided decoding.

        Args:
            next_draft_tokens: Int32 tensor of shape [batch_size, draft_len], the
                drafts of the next step.
            accepted_tokens: Tensor of shape [batch_size, >= draft_len + 1], the
                tokens accepted at this step.
            num_accepted_tokens: Int32 tensor of shape [batch_size], including
                the bonus token in each verification count.
        """
        if self.jump_forward is None or self._skip_inactive():
            return
        self.jump_forward.override_draft_tokens(self, next_draft_tokens,
                                                accepted_tokens,
                                                num_accepted_tokens)

    def execute_draft_batch(self,
                            logits: torch.Tensor,
                            d2t: Optional[torch.Tensor] = None,
                            draft_step: int = 0) -> None:
        """Enqueue the guided decoding of one draft step; see execute."""
        if self._skip_inactive():
            return
        with torch.cuda.stream(self.stream):
            torch.cuda.current_stream().wait_event(self.token_event)
            self.fetch_draft_batch(draft_step=draft_step)
            if draft_step == 0:
                self.rollback_rejected_tokens()
            self.build()
            if draft_step == self.max_num_draft_tokens - 1:
                self.rollback_draft_tokens()
            # Overwrite num_bitmask_tokens since the request might not be updated on CUDA stream yet.
            self.copy_bitmask(num_bitmask_tokens=len(self.requests))
            self.bitmask_event.record()

        torch.cuda.current_stream().wait_event(self.bitmask_event)
        # Overwrite num_bitmask_tokens since the request might not be updated on CUDA stream yet.
        self.apply_bitmask(logits,
                           d2t=d2t,
                           num_bitmask_tokens=len(self.requests))

        self._drain_host_functions()

# Copyright (c) 2026, NVIDIA CORPORATION.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import heapq
import itertools
import math
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from typing import Optional

from tensorrt_llm.bindings.executor import RequestType
from tensorrt_llm.executor.request import DEFAULT_REQUEST_PRIORITY
from tensorrt_llm.llmapi.llm_args import WaitingQueuePolicy
from tensorrt_llm.logger import logger

from ..executor_request_queue import RequestQueueItem


class QueuedLoadTracker:
    """Incremental (requests, tokens) totals for the requests in a waiting queue.

    Queue-depth statistics are read on every sampled iteration, so the totals
    are maintained on insert/remove instead of rescanning the queue. Entries
    are keyed by request id and an id counts once however many queued items
    share it (its tokens are those of the first one added); it stops counting
    when the last of them leaves. Removing an absent id is ignored, so the
    put-back path (pop, then prepend) stays consistent. Every queued item is
    an entry, so membership answers whether an id is queued. An item that is
    not a normal request or lacks a readable ``num_input_tokens`` adds nothing
    to the totals. An id first added that way stays out of them.
    """

    def __init__(self) -> None:
        # request id -> [is_generation_only (None: not counted), tokens,
        # queued items with this id]
        self._entries: dict[int, list] = {}
        self.num_ctx_requests = 0
        self.num_ctx_tokens = 0
        self.num_gen_requests = 0
        self.num_gen_kv_tokens = 0

    def __contains__(self, request_id: int) -> bool:
        return request_id in self._entries

    def queued(self, request_ids: Iterable[int]) -> set[int]:
        """Return the ids in ``request_ids`` that have a queued item."""
        return {request_id for request_id in request_ids if request_id in self._entries}

    def add(self, item: RequestQueueItem) -> None:
        entry = self._entries.get(item.id)
        if entry is not None:
            entry[2] += 1
            return
        if not item.is_normal_request or item.request is None:
            self._entries[item.id] = [None, 0, 1]
            return
        try:
            # The prompt length, with the ids a prompt-tail transport left out.
            tokens = int(item.request.num_input_tokens + item.request.py_prompt_trimmed_prefix)
            is_gen = item.request.request_type == RequestType.REQUEST_TYPE_GENERATION_ONLY
        except (AttributeError, TypeError) as e:
            logger.warning(
                f"Excluding queued item {item.id} from queued counters: "
                f"num_input_tokens not readable ({type(e).__name__})"
            )
            self._entries[item.id] = [None, 0, 1]
            return
        self._entries[item.id] = [is_gen, tokens, 1]
        self._apply(is_gen, tokens, 1)

    def discard(self, request_id: int, *, all_items: bool = False) -> None:
        """Account for one queued item with this id leaving, or all of them."""
        entry = self._entries.get(request_id)
        if entry is None:
            return
        entry[2] -= 1
        if all_items or entry[2] <= 0:
            del self._entries[request_id]
            if entry[0] is not None:
                self._apply(entry[0], entry[1], -1)

    def _apply(self, is_gen: bool, tokens: int, sign: int) -> None:
        if is_gen:
            self.num_gen_requests += sign
            self.num_gen_kv_tokens += sign * tokens
        else:
            self.num_ctx_requests += sign
            self.num_ctx_tokens += sign * tokens

    def totals(self, excluded_ids: Iterable[int] = ()) -> tuple[int, int, int, int]:
        """Return (ctx_requests, ctx_tokens, gen_requests, gen_kv_tokens).

        ``excluded_ids`` (e.g. cancelled requests) are subtracted without
        mutating the tracker; the cost is O(len(excluded_ids)), not O(queue).
        """
        ctx_req, ctx_tok = self.num_ctx_requests, self.num_ctx_tokens
        gen_req, gen_tok = self.num_gen_requests, self.num_gen_kv_tokens
        for request_id in set(excluded_ids):
            entry = self._entries.get(request_id)
            if entry is None or entry[0] is None:
                continue
            if entry[0]:
                gen_req -= 1
                gen_tok -= entry[1]
            else:
                ctx_req -= 1
                ctx_tok -= entry[1]
        return ctx_req, ctx_tok, gen_req, gen_tok


class WaitingQueue(ABC):
    """Abstract base class for waiting queues."""

    @abstractmethod
    def add_request(self, request: RequestQueueItem) -> None:
        """Add a request to the queue according to the policy."""
        pass

    @abstractmethod
    def add_requests(self, requests: Iterable[RequestQueueItem]) -> None:
        """Add multiple requests to the queue according to the policy."""
        pass

    @abstractmethod
    def pop_request(self) -> RequestQueueItem:
        """Pop a request from the queue according to the policy."""
        pass

    @abstractmethod
    def peek_request(self) -> RequestQueueItem:
        """Peek at the request at the front of the queue without removing it."""
        pass

    @abstractmethod
    def peek_requests(self, k: int) -> list[RequestQueueItem]:
        """Return up to ``k`` requests in pop order without removing them.

        Implementations must not copy or sort the whole queue for a small ``k``.
        """
        pass

    def admission_groups(self, requests: list[RequestQueueItem]) -> list[int]:
        """Admission group of each request from ``peek_requests``, numbered in pop order.

        Out-of-order admission must finish a group before the next one. Default:
        one group.
        """
        return [0] * len(requests)

    @abstractmethod
    def prepend_request(self, request: RequestQueueItem) -> None:
        """Re-insert a request that could not be scheduled.

        Implementations must ensure the request is served before any request
        (of equal priority in the case of a priority queue) that was added
        *after* it originally arrived (i.e. it does not lose
        its place to later-arriving requests of equal priority).  For FCFS
        queues this means inserting at the front; for priority queues this
        means using a tiebreaker that sorts ahead of normally-added entries.
        """
        pass

    @abstractmethod
    def prepend_requests(self, requests: Iterable[RequestQueueItem]) -> None:
        """Re-insert multiple requests that could not be scheduled.

        See prepend_request for the ordering contract.  Requests are
        re-inserted such that the first request in the iterable comes out
        first after re-insertion (i.e. original queue order is preserved).
        """
        pass

    def mark_admitted(self, requests: Iterable[RequestQueueItem]) -> None:
        """Called with the popped requests that were admitted, not put back."""

    def remove_by_ids(self, request_ids: set[int]) -> None:
        """Remove the queued items of ``request_ids``; ids that are not queued are ignored.

        Callers pass every pending cancel on each iteration, so this touches
        the queue only when one of the ids is queued.
        """
        queued = self.queued_load.queued(request_ids)
        if not queued:
            return
        self._remove_queued(queued)
        for request_id in queued:
            self.queued_load.discard(request_id, all_items=True)

    @abstractmethod
    def _remove_queued(self, request_ids: set[int]) -> None:
        """Remove every item of ``request_ids``, each of which has a queued item."""
        pass

    queued_load: QueuedLoadTracker

    @abstractmethod
    def __bool__(self) -> bool:
        """Check if queue has any requests."""
        pass

    @abstractmethod
    def __len__(self) -> int:
        """Get number of requests in queue."""
        pass

    @abstractmethod
    def __iter__(self) -> Iterator[RequestQueueItem]:
        """Iterate over the queue according to the policy."""
        pass


class FCFSWaitingQueue(WaitingQueue):
    """A first-come-first-served queue."""

    def __init__(self, requests: Iterable[RequestQueueItem] = ()) -> None:
        self._queue: deque[RequestQueueItem] = deque(requests)
        self.queued_load = QueuedLoadTracker()
        for request in self._queue:
            self.queued_load.add(request)

    @staticmethod
    def _warn_if_priority_set(request: RequestQueueItem) -> None:
        if request.request is not None and request.request.priority != DEFAULT_REQUEST_PRIORITY:
            # Once per process: with output_length_prediction every request has one.
            logger.warning_once(
                "A request has a non-default priority but the FCFS waiting "
                "queue is in use; the priority value will be ignored. "
                "Use WaitingQueuePolicy.PRIORITY to enable priority scheduling.",
                key="fcfs_waiting_queue_ignores_priority",
            )

    def add_request(self, request: RequestQueueItem) -> None:
        """Add a request to the queue according to FCFS policy."""
        self._warn_if_priority_set(request)
        self._queue.append(request)
        self.queued_load.add(request)

    def add_requests(self, requests: Iterable[RequestQueueItem]) -> None:
        """Add multiple requests to the queue according to FCFS policy."""
        requests = list(requests)
        for request in requests:
            self._warn_if_priority_set(request)
        self._queue.extend(requests)
        for request in requests:
            self.queued_load.add(request)

    def pop_request(self) -> RequestQueueItem:
        """Pop a request from the queue according to FCFS policy."""
        request = self._queue.popleft()
        self.queued_load.discard(request.id)
        return request

    def peek_request(self) -> RequestQueueItem:
        """Peek at the next request in the queue without removing it."""
        if not self._queue:
            raise IndexError("peek from an empty queue")
        return self._queue[0]

    def peek_requests(self, k: int) -> list[RequestQueueItem]:
        """Return up to ``k`` requests from the front of the queue, O(k)."""
        return list(itertools.islice(self._queue, max(k, 0)))

    def prepend_request(self, request: RequestQueueItem) -> None:
        """Prepend a request to the front of the queue."""
        self._queue.appendleft(request)
        self.queued_load.add(request)

    def prepend_requests(self, requests: Iterable[RequestQueueItem]) -> None:
        """Prepend all requests from another iterable to the front of this queue.

        Requests are inserted in input order: the first item in ``requests``
        ends up at the front of the queue.
        """
        requests = list(requests)
        self._queue.extendleft(reversed(requests))
        for request in requests:
            self.queued_load.add(request)

    def _remove_queued(self, request_ids: set[int]) -> None:
        self._queue = deque(req for req in self._queue if req.id not in request_ids)

    def __bool__(self) -> bool:
        """Check if queue has any requests."""
        return len(self._queue) > 0

    def __len__(self) -> int:
        """Get number of requests in queue."""
        return len(self._queue)

    def __iter__(self) -> Iterator[RequestQueueItem]:
        """Iterate over the queue according to FCFS policy."""
        return iter(self._queue)


class PriorityWaitingQueue(WaitingQueue):
    """A priority queue that serves higher-priority requests first.

    Requests with equal priority are served in FCFS order (arrival order).
    Priority is read from ``item.request.priority``; the default is DEFAULT_REQUEST_PRIORITY.

    Heap entries are ``(neg_priority, insertion_counter, item)`` tuples.
    Because ``insertion_counter`` is strictly monotonically increasing, no two
    entries share the same first two elements, so ``item`` is never compared
    and does not need to implement ``__lt__``.

    Complexity:
        - add_request / add_requests: O(log n)
        - pop_request / peek_request: O(log n) / O(1)
        - peek_requests(k): O(k log k), without copying or sorting the heap
        - remove_by_ids: O(len(ids)) when none is queued, else O(n) rebuild + O(n) heapify
        - __iter__: O(n log n) over a sorted copy (priority order)
    """

    def __init__(self) -> None:
        # Min-heap of (neg_priority, insertion_counter, RequestQueueItem).
        self._heap: list[tuple] = []
        # _counter assigns strictly increasing non-negative integers to
        # normally-added requests for FCFS tiebreaking within a priority cohort.
        # _prepend_counter assigns strictly decreasing negative integers to
        # prepended requests, guaranteeing they sort before any normally-added
        # request of the same priority.
        self._counter = itertools.count()
        self._prepend_counter = itertools.count(-1, -1)
        self.queued_load = QueuedLoadTracker()

    def _get_priority(self, item: RequestQueueItem) -> float:
        if item.request is not None:
            return item.request.priority
        return DEFAULT_REQUEST_PRIORITY

    def _push(self, item: RequestQueueItem) -> None:
        entry = (-self._get_priority(item), next(self._counter), item)
        heapq.heappush(self._heap, entry)
        self.queued_load.add(item)

    def _push_front(self, item: RequestQueueItem) -> None:
        entry = (-self._get_priority(item), next(self._prepend_counter), item)
        heapq.heappush(self._heap, entry)
        self.queued_load.add(item)

    def add_request(self, request: RequestQueueItem) -> None:
        """Add a request to the queue in priority order."""
        self._push(request)

    def add_requests(self, requests: Iterable[RequestQueueItem]) -> None:
        """Add multiple requests to the queue in priority order."""
        for request in requests:
            self._push(request)

    def pop_request(self) -> RequestQueueItem:
        """Pop the highest-priority request (FCFS tiebreak)."""
        if not self._heap:
            raise IndexError("pop from an empty queue")
        _, _, item = heapq.heappop(self._heap)
        self.queued_load.discard(item.id)
        return item

    def peek_request(self) -> RequestQueueItem:
        """Return the highest-priority request without removing it."""
        if not self._heap:
            raise IndexError("peek from an empty queue")
        return self._heap[0][2]

    def peek_requests(self, k: int) -> list[RequestQueueItem]:
        """Return up to ``k`` requests in priority order without removing them.

        Best-first over the heap's tree: an entry's children are its only successors, so the walk reads O(k) entries
        and the whole heap is never scanned.
        """
        heap = self._heap
        frontier = [(heap[0], 0)] if heap and k > 0 else []
        result = []
        while frontier and len(result) < k:
            entry, index = heapq.heappop(frontier)
            result.append(entry[2])
            for child in (2 * index + 1, 2 * index + 2):
                if child < len(heap):
                    heapq.heappush(frontier, (heap[child], child))
        return result

    def admission_groups(self, requests: list[RequestQueueItem]) -> list[int]:
        """One group per priority."""
        groups = []
        group = 0
        for i, request in enumerate(requests):
            if i and self._get_priority(request) != self._get_priority(requests[i - 1]):
                group += 1
            groups.append(group)
        return groups

    def prepend_request(self, request: RequestQueueItem) -> None:
        """Re-insert a request ahead of all normally-added requests of the same priority.

        Uses a strictly decreasing counter so the request sorts before any
        request added via add_request / add_requests, preserving FCFS order
        within a priority cohort when requests are returned to the queue.
        """
        self._push_front(request)

    def prepend_requests(self, requests: Iterable[RequestQueueItem]) -> None:
        """Re-insert requests ahead of all normally-added requests of the same priority.

        Requests are pushed in *reverse* iteration order so that the first
        item in ``requests`` ends up with the most-negative prepend counter
        and therefore sorts first within its priority cohort.  This means
        the first request in the iterable comes out first after re-insertion,
        preserving original queue order without any reversal by the caller.
        """
        for request in reversed(list(requests)):
            self._push_front(request)

    def _remove_queued(self, request_ids: set[int]) -> None:
        self._heap = [e for e in self._heap if e[2].id not in request_ids]
        heapq.heapify(self._heap)

    def __bool__(self) -> bool:
        return len(self._heap) > 0

    def __len__(self) -> int:
        return len(self._heap)

    def __iter__(self) -> Iterator[RequestQueueItem]:
        """Iterate over requests in descending priority order.

        Returns a generator over a snapshot of the heap taken at call time.
        Modifications to the queue after iteration begins are not reflected.
        """
        return (e[2] for e in sorted(self._heap))


def _heap_smallest(heap: list, k: int, keep: Callable[[tuple], bool]) -> list:
    """Up to ``k`` smallest entries of ``heap`` that ``keep`` accepts, in order.

    Walks the heap best-first, visiting O(k + skipped) entries instead of the whole heap.
    """
    out = []
    frontier = [(heap[0], 0)] if heap and k > 0 else []
    while frontier and len(out) < k:
        entry, idx = heapq.heappop(frontier)
        if keep(entry):
            out.append(entry)
        for child in (2 * idx + 1, 2 * idx + 2):
            if child < len(heap):
                heapq.heappush(frontier, (heap[child], child))
    return out


class AgingPriorityWaitingQueue(WaitingQueue):
    """``PriorityWaitingQueue`` with a wait cap.

    Serves the highest ``request.priority`` first; ties go in arrival order. A request
    that has waited ``max_wait_s`` since it reached the server (``admit_orig_arrival`` in
    disaggregated serving, else ``admit_arrival``) goes ahead of every request that has
    not, oldest first.

    Every rank pops the same order: the keys are the broadcast request's priority, the
    arrival order and rank 0's arrival stamps against rank 0's clock (``set_now``). A
    request put back keeps its arrival sequence.

    Waiting requests sit in a ``(-priority, seq)`` heap and an ``(arrival, seq)`` heap;
    ``set_now`` moves the newly aged ones into an aged ``(arrival, seq)`` heap that is
    served first. Entries an aged or popped request leaves behind in the first two heaps
    are skipped when reached.
    """

    def __init__(self, max_wait_s: float) -> None:
        if not (math.isfinite(max_wait_s) and max_wait_s > 0.0):
            raise ValueError(f"max_wait_s={max_wait_s!r} must be a positive number")
        self.max_wait_s = max_wait_s
        self._now: Optional[float] = None
        # Arrival sequence -> queued request.
        self._items: dict[int, RequestQueueItem] = {}
        # Arrival sequences of the queued requests in _aged_heap.
        self._aged: set[int] = set()
        self._priority_heap: list[tuple[float, int]] = []
        self._arrival_heap: list[tuple[float, int]] = []
        self._aged_heap: list[tuple[float, int]] = []
        # Arrival sequences with an entry in _arrival_heap. A pop from _priority_heap leaves the
        # arrival entry in place, so a request put back reuses it rather than adding another.
        self._in_arrival_heap: set[int] = set()
        self._counter = itertools.count()
        # For a request put back that was never added.
        self._prepend_counter = itertools.count(-1, -1)
        # Request id -> arrival sequence, while queued or popped and not yet admitted.
        self._seq: dict[int, int] = {}
        self.queued_load = QueuedLoadTracker()

    def set_now(self, now: Optional[float]) -> None:
        """Rank 0's clock, set once per iteration before the pops; None keeps the last value."""
        if now is None:
            return
        self._now = now
        heap = self._arrival_heap
        while heap and now - heap[0][0] >= self.max_wait_s:
            arrival, seq = heapq.heappop(heap)
            self._in_arrival_heap.discard(seq)
            if self._waiting((arrival, seq)):
                self._aged.add(seq)
                heapq.heappush(self._aged_heap, (arrival, seq))

    @staticmethod
    def _arrival_of(item: RequestQueueItem) -> Optional[float]:
        if item.admit_orig_arrival is not None:
            return item.admit_orig_arrival
        return item.admit_arrival

    @staticmethod
    def _priority_of(item: RequestQueueItem) -> float:
        if item.request is not None:
            return item.request.priority
        return DEFAULT_REQUEST_PRIORITY

    def _waiting(self, entry: tuple) -> bool:
        """Whether a heap entry ``(key, seq)`` is a queued request that has not aged."""
        seq = entry[1]
        return seq in self._items and seq not in self._aged

    def _push(self, item: RequestQueueItem, seq: int) -> None:
        self._items[seq] = item
        self._seq[item.id] = seq
        self.queued_load.add(item)
        arrival = self._arrival_of(item)
        if arrival is not None and self._now is not None and self._now - arrival >= self.max_wait_s:
            self._aged.add(seq)
            heapq.heappush(self._aged_heap, (arrival, seq))
            return
        heapq.heappush(self._priority_heap, (-self._priority_of(item), seq))
        if arrival is not None and seq not in self._in_arrival_heap:
            self._in_arrival_heap.add(seq)
            heapq.heappush(self._arrival_heap, (arrival, seq))
        if len(self._priority_heap) + len(self._arrival_heap) > 4 * len(self._items) + 64:
            self._compact()

    def _compact(self) -> None:
        """Drop the entries of requests that aged or left the queue."""
        self._priority_heap = [e for e in self._priority_heap if self._waiting(e)]
        self._arrival_heap = [e for e in self._arrival_heap if self._waiting(e)]
        self._in_arrival_heap = {seq for _, seq in self._arrival_heap}
        self._aged_heap = [e for e in self._aged_heap if e[1] in self._items]
        for heap in (self._priority_heap, self._arrival_heap, self._aged_heap):
            heapq.heapify(heap)

    def _priority_head(self) -> tuple[float, int]:
        heap = self._priority_heap
        while not self._waiting(heap[0]):
            heapq.heappop(heap)
        return heap[0]

    def add_request(self, request: RequestQueueItem) -> None:
        self._push(request, next(self._counter))

    def add_requests(self, requests: Iterable[RequestQueueItem]) -> None:
        for request in requests:
            self.add_request(request)

    def pop_request(self) -> RequestQueueItem:
        if not self._items:
            raise IndexError("pop from an empty queue")
        # Unreachable from the executor: requests enter the queue only in
        # _fetch_and_enqueue_requests, after set_now(rank0_now) on every rank, and the
        # broadcaster's sync_clock (on with this queue) sets rank0_now on each broadcast.
        if self._now is None:
            raise RuntimeError("AgingPriorityWaitingQueue needs set_now() before the first pop")
        if self._aged_heap:
            _, seq = heapq.heappop(self._aged_heap)
            self._aged.discard(seq)
        else:
            _, seq = self._priority_head()
            heapq.heappop(self._priority_heap)
        item = self._items.pop(seq)
        self.queued_load.discard(item.id)
        return item

    def peek_request(self) -> RequestQueueItem:
        if not self._items:
            raise IndexError("peek from an empty queue")
        if self._aged_heap:
            return self._items[self._aged_heap[0][1]]
        return self._items[self._priority_head()[1]]

    def peek_requests(self, k: int) -> list[RequestQueueItem]:
        """Up to ``k`` requests in pop order, O(k log k) plus skipped entries."""
        aged = _heap_smallest(self._aged_heap, k, lambda entry: True)
        rest = _heap_smallest(self._priority_heap, k - len(aged), self._waiting)
        return [self._items[entry[1]] for entry in aged + rest]

    def admission_groups(self, requests: list[RequestQueueItem]) -> list[int]:
        """One group per aged request, in pop order, then one per priority (as ``PriorityWaitingQueue``)."""
        groups = []
        group = -1
        num_aged = 0
        for i, request in enumerate(requests):
            if num_aged == i and self._seq.get(request.id) in self._aged:
                num_aged += 1
                group += 1
            elif i == num_aged or self._priority_of(request) != self._priority_of(requests[i - 1]):
                group += 1
            groups.append(group)
        return groups

    def prepend_request(self, request: RequestQueueItem) -> None:
        seq = self._seq.get(request.id)
        self._push(request, seq if seq is not None else next(self._prepend_counter))

    def prepend_requests(self, requests: Iterable[RequestQueueItem]) -> None:
        # Reversed, so that among requests without an arrival sequence the first gets the lowest one.
        for request in reversed(list(requests)):
            self.prepend_request(request)

    def mark_admitted(self, requests: Iterable[RequestQueueItem]) -> None:
        for request in requests:
            self._seq.pop(request.id, None)

    def remove_by_ids(self, request_ids: set[int]) -> None:
        # A popped request keeps its arrival sequence until admitted or removed,
        # so it is cleared even for an id that is no longer queued.
        for request_id in request_ids:
            self._seq.pop(request_id, None)
        super().remove_by_ids(request_ids)

    def _remove_queued(self, request_ids: set[int]) -> None:
        self._items = {s: item for s, item in self._items.items() if item.id not in request_ids}
        self._aged &= self._items.keys()
        self._compact()

    def __bool__(self) -> bool:
        return len(self._items) > 0

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[RequestQueueItem]:
        """Requests in pop order, over a snapshot taken at call time (O(n log n))."""
        aged = sorted(self._aged_heap)
        rest = sorted(e for e in self._priority_heap if self._waiting(e))
        return iter([self._items[entry[1]] for entry in aged + rest])


def create_waiting_queue(
    policy: WaitingQueuePolicy = WaitingQueuePolicy.FCFS,
    gen_admission=None,
    max_wait_s: Optional[float] = None,
) -> WaitingQueue:
    """Create a waiting queue based on the specified policy.

    Args:
        policy: The scheduling policy to use.
        gen_admission: Optional ``GenAdmissionConfig``; overrides ``policy`` when enabled.
        max_wait_s: The wait cap of ``WaitingQueuePolicy.PRIORITY``; None: no cap.

    Returns:
        A WaitingQueue instance.
    """
    if max_wait_s is not None:
        if policy != WaitingQueuePolicy.PRIORITY:
            raise ValueError(f"max_wait_s needs waiting_queue_policy=priority, not {policy}")
        if gen_admission is not None and gen_admission.enabled:
            raise ValueError(
                f"waiting_queue_max_wait_s cannot be combined with GEN admission by original "
                f"arrival ({gen_admission.describe()})"
            )
        return AgingPriorityWaitingQueue(max_wait_s)
    if gen_admission is not None and gen_admission.enabled:
        from .gen_admission_queue import GenAdmissionWaitingQueue

        if policy != WaitingQueuePolicy.FCFS:
            logger.warning(
                f"[gen_admission] {gen_admission.describe()} overrides "
                f"waiting_queue_policy={policy}; request priorities are ignored."
            )
        return GenAdmissionWaitingQueue(gen_admission)
    if policy == WaitingQueuePolicy.FCFS:
        return FCFSWaitingQueue()
    elif policy == WaitingQueuePolicy.PRIORITY:
        return PriorityWaitingQueue()
    else:
        raise ValueError(f"Unsupported waiting queue policy: {policy}")

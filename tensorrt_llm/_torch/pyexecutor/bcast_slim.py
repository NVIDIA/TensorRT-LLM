# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Slim request broadcast for attention DP (opt-in, ``TRTLLM_M31_ENABLE_BCAST_SLIM=1``).

Under attention DP rank 0 broadcasts every new request to every rank, although only the rank the router picks
keeps it: with long prompts each request is mostly its token buffer (about 4 bytes per prompt token), so every
admission costs every rank a large broadcast and an unpickle before the step's forward is launched.

With this mode rank 0 broadcasts, for each generation-only request, a ``SlimRequest`` routing header instead of the
request: the fields the waiting queue and the routers read before routing, plus the size of the request's
serialized payload. Every rank routes the headers exactly as it would route the requests. Right after routing,
rank 0 sends each payload point to point to the rank that admits it (``PAYLOAD_TAG`` on the world communicator),
that rank receives it into a buffer of the advertised size, and the routed header is replaced by the full queue
item before anything else reads it. The payload is the same pickled ``RequestQueueItem`` plus the same Python-only
request objects the full broadcast carries.

Ordering and completion (``SlimPayloadExchange.deliver``, called by every rank at the same point, right after
routing, with the same routed lists):

* Rank 0 posts one send per routed header whose owner is another rank, in owner order and routed order, then
  waits for all of them before it returns. Each owner posts one receive per header routed to it, in routed order,
  then waits for all of them. Messages of one (rank 0, owner) pair match in posting order.
* No collective runs between the posts and the waits on either side, so the exchange completes without any MPI
  progress from inside collectives, whatever the transport or collective component.
* Every failure is loud: a payload of the wrong size fails the receive (MPI truncation), and a payload for another
  request id raises.

Arming (``agree``): every rank of an executor where the mode can apply contributes one agreement row at startup
(``AGREEMENT_FIELDS``) to a single all-gather; the mode engages on every rank only if all rows are equal and ask
for it, else every rank keeps the full broadcast and logs which fields differ. Rank 0 keeps the full request in its
own waiting queue, as with the full broadcast.
"""

from __future__ import annotations

import dataclasses
import os
import pickle  # nosec B403
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ENABLE_ENV = "TRTLLM_M31_ENABLE_BCAST_SLIM"
#: Point-to-point tag of the payload messages (world communicator); apart from the PP (20000-20100), owner-prompt
#: (21000), autotuner (30000) and MNNVL (31415) tags.
PAYLOAD_TAG = 21017
#: The startup agreement row, in order. The request-build settings are part of it so that a decode environment that
#: differs between ranks is reported and runs the full broadcast.
AGREEMENT_FIELDS: Tuple[str, ...] = (
    "requested",
    "eligible",
    "world_size",
    "router",
    "needs_prefix_matches",
    "postlaunch_build",
    "postlaunch_genprep",
    "overlap_loop",
    "postlaunch_min_tokens",
)


def slim_requested() -> bool:
    """Whether this process asks for the slim broadcast (every rank must ask; see ``agree``)."""
    return os.environ.get(ENABLE_ENV, "0") == "1"


def agreement_row(**fields: Any) -> Tuple:
    """This rank's agreement row: the values of ``AGREEMENT_FIELDS``, in order (all of them required)."""
    missing = [name for name in AGREEMENT_FIELDS if name not in fields]
    extra = [name for name in fields if name not in AGREEMENT_FIELDS]
    if missing or extra:
        raise ValueError(f"agreement row: missing {missing}, unknown {extra}")
    return tuple(fields[name] for name in AGREEMENT_FIELDS)


def agree(rows: Sequence[Tuple]) -> Tuple[bool, List[str]]:
    """Decide the mode from every rank's agreement row (the same answer on every rank).

    Returns ``(engaged, differing)``: ``differing`` names the fields whose values are not equal on every rank;
    ``engaged`` is True only when no field differs and the rows ask for the mode and are eligible for it.
    """
    if not rows:
        return False, []
    differing = [
        name
        for index, name in enumerate(AGREEMENT_FIELDS)
        if any(len(row) != len(AGREEMENT_FIELDS) or row[index] != rows[0][index] for row in rows)
    ]
    first = dict(zip(AGREEMENT_FIELDS, rows[0]))
    engaged = not differing and bool(first["requested"]) and bool(first["eligible"])
    return engaged, differing


class SlimRequest:
    """Routing header of a generation-only request, broadcast instead of the request.

    Carries what the waiting queue, the routers and the admission error path read before a request is routed, as
    the full broadcast would deliver it, and the byte size of the payload the owner receives. Reading the prompt
    tokens or any other request field from a header raises: such a reader needs the full request, and a silent
    default would route differently than the full broadcast.
    """

    __slots__ = (
        "request_id",
        "request_type",
        "num_input_tokens",
        "priority",
        "client_id",
        "py_scheduling_params",
        "py_conversation_params",
        "payload_nbytes",
        "py_prompt_trimmed_prefix",
        "py_uncached_prefill_tokens",
    )

    def __init__(
        self,
        *,
        request_id: int,
        request_type: Any,
        num_input_tokens: int,
        priority: Any,
        client_id: Any,
        py_scheduling_params: Any,
        py_conversation_params: Any,
        payload_nbytes: int,
        py_prompt_trimmed_prefix: int = 0,
        py_uncached_prefill_tokens: Any = None,
    ):
        self.request_id = request_id
        self.request_type = request_type
        self.num_input_tokens = num_input_tokens
        self.priority = priority
        self.client_id = client_id
        self.py_scheduling_params = py_scheduling_params
        self.py_conversation_params = py_conversation_params
        self.payload_nbytes = payload_nbytes
        # Every rank's queue counts a prompt as num_input_tokens plus the ids a prompt-tail transport left out.
        self.py_prompt_trimmed_prefix = py_prompt_trimmed_prefix
        # The ADP router's placement estimate, which it writes on every rank's copy of a placed request.
        self.py_uncached_prefill_tokens = py_uncached_prefill_tokens

    @classmethod
    def from_request(cls, request_id: int, request: Any, payload_nbytes: int) -> "SlimRequest":
        """The header of ``request``; reads the attributes the full broadcast would make visible.

        ``py_conversation_params`` is read without a default, as the full broadcast collects it.
        """
        return cls(
            request_id=request_id,
            request_type=request.request_type,
            num_input_tokens=int(request.num_input_tokens),
            priority=request.priority,
            client_id=request.client_id,
            py_scheduling_params=getattr(request, "py_scheduling_params", None),
            py_conversation_params=request.py_conversation_params,
            payload_nbytes=int(payload_nbytes),
            py_prompt_trimmed_prefix=int(getattr(request, "py_prompt_trimmed_prefix", 0) or 0),
        )

    def __reduce__(self):
        return (_rebuild_slim_request, (tuple(getattr(self, name) for name in self.__slots__),))

    def __getattr__(self, name: str):
        # Only reached for names that are not slots.
        if (name.startswith("__") and name.endswith("__")) or name in SlimRequest.__slots__:
            # Dunder lookups, or a slot not set yet (only while unpickling).
            raise AttributeError(name)
        request_id = object.__getattribute__(self, "request_id")
        raise RuntimeError(
            f"BCAST_SLIM: request {request_id} is a routing header here; '{name}' is only on the full "
            f"request, which reaches the rank that admits it (unset {ENABLE_ENV} to broadcast full requests)"
        )

    def __repr__(self) -> str:
        return (
            f"SlimRequest(id={self.request_id}, tokens={self.num_input_tokens}, "
            f"payload_nbytes={self.payload_nbytes})"
        )


def _rebuild_slim_request(values: Tuple) -> SlimRequest:
    header = SlimRequest.__new__(SlimRequest)
    for name, value in zip(SlimRequest.__slots__, values):
        object.__setattr__(header, name, value)
    return header


def is_slim_item(item: Any) -> bool:
    """Whether a queue item carries a routing header instead of its request."""
    return isinstance(getattr(item, "request", None), SlimRequest)


class SlimPayloadExchange:
    """Rank 0's payload sends and the owners' receives of one executor (see the module docstring).

    Args:
        comm: the world communicator (``Isend`` / ``Irecv`` returning requests with ``Wait``).
        rank: this rank (world rank; attention DP without PP or CP, so the attention-DP rank too).
        world_rank_of: maps an attention-DP rank to its world rank.
        collect_py_objects: collects the Python-only request objects of a list of queue items, as the full
            broadcast does (returns a tuple of ``(attribute, {request id: object})``).
        attach_py_objects: attaches such a tuple to a list of queue items.
    """

    def __init__(
        self,
        comm: Any,
        rank: int,
        world_rank_of: Callable[[int], int],
        collect_py_objects: Callable[[List], Tuple],
        attach_py_objects: Callable[[List, Tuple], None],
    ):
        self.comm = comm
        self.rank = rank
        self.world_rank_of = world_rank_of
        self.collect_py_objects = collect_py_objects
        self.attach_py_objects = attach_py_objects
        # Rank 0: serialized payloads of broadcast headers not yet routed (request id -> bytes).
        self._outgoing: Dict[int, bytes] = {}
        # Counters (tests).
        self.num_deliveries = 0
        self.num_headers = 0
        self.num_fallbacks = 0
        self.num_sent = 0
        self.bytes_sent = 0
        self.num_received = 0
        self.bytes_received = 0

    # ---- rank 0: broadcast ----

    @staticmethod
    def slimmable(item: Any, generation_only_type: Any) -> bool:
        """A normal generation-only request without child requests."""
        request = getattr(item, "request", None)
        return (
            request is not None
            and item.is_normal_request
            and not item.child_req_ids
            and request.request_type == generation_only_type
        )

    def make_headers(
        self, new_requests: List, generation_only_type: Any
    ) -> Tuple[List, Optional[Tuple]]:
        """Rank 0: the broadcast payload with headers for the slimmable requests.

        Returns ``(items, py_request_objects)``: the queue items to broadcast (headers in place of the slimmable
        requests, every other item unchanged) and the Python-only objects of the unchanged items. Raises if a
        payload cannot be serialized; the caller then broadcasts the full requests.
        """
        items: List = []
        full: List = []
        payloads: Dict[int, bytes] = {}
        for item in new_requests:
            if not self.slimmable(item, generation_only_type):
                items.append(item)
                full.append(item)
                continue
            py_objects = self.collect_py_objects([item])
            payload = pickle.dumps((item, py_objects), protocol=pickle.HIGHEST_PROTOCOL)
            header = SlimRequest.from_request(item.id, item.request, len(payload))
            items.append(dataclasses.replace(item, request=header))
            payloads[item.id] = payload
        py_request_objects = self.collect_py_objects(full) if full else None
        # Only once every payload serialized.
        self._outgoing.update(payloads)
        self.num_headers += len(payloads)
        return items, py_request_objects

    # ---- after routing: every rank ----

    def deliver(self, routed: Dict[int, List]) -> None:
        """Deliver the payloads of the routed headers; every rank calls it right after routing.

        ``routed`` maps attention-DP ranks to their routed queue items and is identical on every rank. Rank 0 sends
        and waits for its sends; an owner receives and replaces each header in ``routed[rank]`` by its full queue
        item, in place. Returns once this rank's part of the exchange is complete.
        """
        self.num_deliveries += 1
        if self.rank == 0:
            self._send_routed(routed)
        else:
            self._receive_routed(routed.get(self.rank))

    def _send_routed(self, routed: Dict[int, List]) -> None:
        if not self._outgoing:
            return
        posted = []
        for owner in sorted(routed):
            for item in routed[owner]:
                payload = self._outgoing.pop(item.id, None)
                if payload is None or owner == 0:
                    # Sent in full, or kept by rank 0 itself (its queue holds the full request).
                    continue
                request = self.comm.Isend(payload, dest=self.world_rank_of(owner), tag=PAYLOAD_TAG)
                # The payload must stay alive until its send completes.
                posted.append((request, payload))
                self.num_sent += 1
                self.bytes_sent += len(payload)
        for request, _ in posted:
            request.Wait()

    def _receive_routed(self, items: Optional[List]) -> None:
        if not items:
            return
        posted = []
        for index, item in enumerate(items):
            header = getattr(item, "request", None)
            if not isinstance(header, SlimRequest):
                continue
            buf = bytearray(header.payload_nbytes)
            request = self.comm.Irecv(buf, source=self.world_rank_of(0), tag=PAYLOAD_TAG)
            posted.append((index, item, buf, request))
        for index, item, buf, request in posted:
            request.Wait()
            full_item, py_objects = pickle.loads(buf)  # nosec B301
            if full_item.id != item.id:
                raise RuntimeError(
                    f"BCAST_SLIM: expected the payload of request {item.id}, received request {full_item.id}"
                )
            if py_objects:
                self.attach_py_objects([full_item], py_objects)
            items[index] = full_item
            self.num_received += 1
            self.bytes_received += len(buf)

    # ---- rank 0 ----

    def drop_unrouted(self, waiting_ids: Callable[[], set]) -> None:
        """Rank 0: forget payloads of headers that left the waiting queue unrouted (canceled requests)."""
        if not self._outgoing:
            return
        live = waiting_ids()
        for request_id in [rid for rid in self._outgoing if rid not in live]:
            del self._outgoing[request_id]

    @property
    def num_outgoing(self) -> int:
        return len(self._outgoing)

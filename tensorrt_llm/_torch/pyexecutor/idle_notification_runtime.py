# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker-owned notification transport for non-pipelined MPI executors."""

from __future__ import annotations

import errno
import ipaddress
import json
import os
import socket
import threading
import time
import urllib.parse
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, NamedTuple, cast

from . import remote_wake
from .cpu_wake import NodeWakeGroup, WakeTier, node_wake_supported
from .idle_notification import IdleRequestNotification, Notice

if TYPE_CHECKING:
    import zmq
    from mpi4py import MPI

    from tensorrt_llm.executor.ipc import ZeroMqQueue
    from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig, MTPDecodingConfig

    from .py_executor import PyExecutor


def _one_engine_spec_worker(executor: PyExecutor) -> object | None:
    """Return the selected model's one-engine speculative worker.

    A multimodal wrapper runs its language model's forward, where that worker
    drafts and commits, and need not expose the worker as its own spec_worker.
    """
    worker = executor.model_engine._get_spec_worker()
    if worker is not None:
        return worker
    try:
        language_model = executor.model_engine.model.language_model
    except (AttributeError, NotImplementedError):  # The multimodal mixin's default raises.
        return None
    return getattr(language_model, "spec_worker", None)


def _validate_speculative_progress(executor: PyExecutor) -> None:
    """Admit the audited request-bound speculative implementations."""
    config = executor.model_engine.spec_config
    drafter = executor.drafter
    if config is None and drafter is None and executor.draft_model_engine is None:
        return

    # The engine does not import the frontend's config classes: each config's decoding_type
    # names its kind, as for the engine's other dispatches, and a cast names its class for the
    # type checker only. The worker, drafter and metadata types below stay exact.
    decoding = getattr(config, "decoding_type", None)
    if config is not None and decoding == "MTP":
        from ..speculative.eagle3 import Eagle3OneModelSpecMetadata, MTPEagleWorker
        from ..speculative.mtp import MTPSpecMetadata, MTPWorker
        from ..speculative.mtp_dynamic_tree import MTPEagleDynamicTreeWorker

        mtp = cast("MTPDecodingConfig", config)
        worker = _one_engine_spec_worker(executor)
        metadata = executor.model_engine.spec_metadata
        if config.spec_dec_mode.is_mtp_vanilla():
            worker_type = MTPWorker
            metadata_type = MTPSpecMetadata
        else:
            worker_type = MTPEagleDynamicTreeWorker if mtp.use_dynamic_tree else MTPEagleWorker
            metadata_type = Eagle3OneModelSpecMetadata
        # These built-in workers draft and commit state inside the selected
        # model forward. Retained hidden states/SA caches are not independent
        # completion jobs. Do not infer the same contract for custom workers.
        if (
            drafter is not None
            or executor.draft_model_engine is not None
            or type(worker) is not worker_type
            or type(worker.spec_config) is not type(config)
            or worker.spec_config != config
            or worker._auxiliary_state_handlers
            or type(metadata) is not metadata_type
            or metadata.spec_dec_mode != config.spec_dec_mode
        ):
            raise ValueError(
                "Idle notification requires the initialized built-in MTP worker/metadata"
            )
        return

    if config is not None and decoding == "DSpark":
        from ..speculative.dflash import DFlashSpecMetadata
        from ..speculative.dspark import DSparkSpecMetadata, DSparkWorker, DSv4DSparkWorker
        from .resource_manager import ResourceManagerType

        dspark = cast("DSparkDecodingConfig", config)
        worker = _one_engine_spec_worker(executor)
        metadata = executor.model_engine.spec_metadata
        # The checkpoint's form selects the worker and metadata, as in their factories.
        if dspark.draft_is_embedded_in_target:
            worker_type, metadata_type = DSv4DSparkWorker, DSparkSpecMetadata
        else:
            worker_type, metadata_type = DSparkWorker, DFlashSpecMetadata
        manager = executor.resource_manager.get_resource_manager(
            ResourceManagerType.SPEC_RESOURCE_MANAGER
        )
        # These built-in workers accept, verify and draft inside the selected
        # model forward, and their draft context (rolling windows or paged draft
        # KV) is request state. Confidence scheduling keeps policy state across
        # iterations and the cost profiler replaces that policy; their progress
        # contracts are not assumed here.
        if (
            drafter is not None
            or executor.draft_model_engine is not None
            or type(worker) is not worker_type
            or type(worker.spec_config) is not type(config)
            or worker.spec_config != config
            or worker._auxiliary_state_handlers
            or type(metadata) is not metadata_type
            or metadata.spec_dec_mode != config.spec_dec_mode
            or manager is not None
            or dspark.enable_confidence_scheduling
            or executor._dspark_cost_profiler is not None
        ):
            raise ValueError(
                "Idle notification requires the initialized built-in DSpark worker/metadata"
            )
        return

    if config is not None and decoding == "SA":
        from ..speculative.sa_worker import SASpecMetadata, SAWorker
        from ..speculative.suffix_automaton import SuffixAutomatonManager
        from .resource_manager import ResourceManagerType

        engine = executor.model_engine
        model = engine.model
        worker = engine._get_spec_worker()
        metadata = engine.spec_metadata
        manager = executor.resource_manager.get_resource_manager(
            ResourceManagerType.SPEC_RESOURCE_MANAGER
        )
        # SA runs inside the selected model forward. ModelLoader may deepcopy
        # its ModelConfig, so the worker must share the selected model's config
        # object, while that config must equal the engine's typed SA config.
        # Pending copies/masks are next-forward state, not completion jobs;
        # native SA operations use the existing current CUDA stream.
        if (
            drafter is not None
            or executor.draft_model_engine is not None
            or type(worker) is not SAWorker
            or model.spec_worker is not worker
            or type(model.spec_config) is not type(config)
            or worker.spec_config is not model.spec_config
            or model.spec_config != config
            or model.draft_model is not None
            or worker._auxiliary_state_handlers
            or type(metadata) is not SASpecMetadata
            or type(manager) is not SuffixAutomatonManager
            or metadata.sa_manager is not manager
            or metadata.spec_dec_mode != config.spec_dec_mode
        ):
            raise ValueError("Idle notification requires the initialized built-in SA worker/pool")
        return

    from ..speculative.ngram import NGramDrafter, NGramPoolManager

    # NGram's factory-owned drafter and pool execute inline over scheduled
    # generation requests. There is no background completion to wake an empty
    # executor. Exact types intentionally exclude user-provided implementations
    # whose progress contract is not implied by the Drafter base class.
    if (
        decoding != "NGram"
        or type(drafter) is not NGramDrafter
        or type(drafter.spec_resource_manager) is not NGramPoolManager
        or drafter.spec_config is not config
        or executor.draft_model_engine is not None
    ):
        raise ValueError(
            "Idle notification requires request-bound built-in NGram, SA, MTP or DSpark speculation"
        )


def can_park_idle_requests(executor: PyExecutor, holds_requests: bool = False) -> bool:
    """Agree on quiescence before the existing idle request fetch can block.

    Every rank calls it together: with attention DP at a group-uniform idle
    boundary (no pending control request, global live-request count and
    replicated waiting queue both empty), and without it after rank 0's count
    probe proposed to wait for a request (``IdleRequestNotification.count``).
    There each rank reads its own live and waiting requests, which a fatal
    error clears on its own rank only, so a rank that still holds some
    (``holds_requests``) votes busy. A completed request can still own a send
    or save that a KV connector tracks, a cancelled generation receive or a
    context source claim can still be retiring, a cancellation can still wait
    for the loop-head vote, and an attention-DP peer can own work absent on
    rank zero, and a fatal error sets ``is_shutdown`` on its own rank only.
    Each of these may hold on one rank only, so each counts as busy here
    rather than at the boundary. Keep the ordinary executor loop progressing
    until every rank has drained it.

    A context send that only the KV cache transceiver tracks is not busy here.
    As without notification, the idle fetch then waits no longer than the
    transfer poll interval (``PyExecutor._idle_kv_transfer_poll_timeout``,
    which every rank of the group agrees on), the followers park through that
    wait, and the next pass reaps the sends that completed.
    """
    transceiver = executor.kv_cache_transceiver
    pending = (
        holds_requests
        or executor.is_shutdown
        or executor._has_pending_connector_transfers()
        or (transceiver is not None and not transceiver.check_gen_transfer_complete())
        or executor.disagg.has_local_retiring_gen_receives
        or executor._has_pending_context_retirement()
        or bool(
            executor.canceled_req_ids
            and transceiver is not None
            and executor.disagg.requires_gen_cancellation_consensus
        )
        or bool(executor._pending_response_terminations)
        or bool(executor.control_requests)
        or bool(executor.request_accumulated)
    )
    idle = not any(executor.dist.allgather(pending))
    # Each rank entered the allgather only after it took every notice sent before it, so no
    # follower still waits for one of those: the executor's notification runtime is told.
    runtime = getattr(executor, "_idle_notification_runtime", None)
    if runtime is not None:
        runtime.vote_completed()
    return idle


def _validate_progress_modes(executor: PyExecutor) -> None:
    dist = executor.dist
    # With PP disabled, RequestBroadcaster sends both its count header and
    # payload through the same MPI world. CP partitions request contents only
    # after that broadcast; it does not require another idle progress source.
    if (
        dist.world_size < 2
        or dist.tp_size * dist.cp_size != dist.world_size
        or dist.pp_size != 1
        or executor._disable_mpi
    ):
        raise ValueError("Idle notification requires non-pipelined MPI TP/CP")
    # Rebalance is deliberately not a gate: each ordinary executor loop checks
    # it before fetching requests, and the original idle leader already blocks
    # at that fetch. Parking followers does not remove a progress callback.
    if executor._resource_governor_enabled is not False:
        raise ValueError(
            "Idle notification does not support the independent resource-governor queue"
        )
    if (
        executor.llm_args.sleep_config is not None
        or executor._gen_admission.enabled
        or executor.request_broadcaster.sync_clock
        or executor._first_token_timer is not None
    ):
        raise ValueError("Idle notification requires no sleep or timed admission")
    # Checkpoint mode parks the scheduler across control calls and leaves the
    # process's capture and restore to an external tool. This runtime's
    # channels are process state that contract does not carry.
    if executor.checkpoint is not None:
        raise ValueError("Idle notification does not support checkpoint mode")
    # A model's own broadcaster (RuntimeHooks.request_broadcaster_cls) that overrides
    # broadcast() takes none of the idle hooks, and need not return the requests rank 0's
    # deferred fetch took, so its group keeps the existing wait.
    from .request_utils import RequestBroadcaster

    broadcaster = executor.request_broadcaster
    if (
        isinstance(broadcaster, RequestBroadcaster)
        and type(broadcaster).broadcast is not RequestBroadcaster.broadcast
    ):
        raise ValueError("Idle notification requires RequestBroadcaster's own broadcast()")
    # Without attention DP, a staged benchmark schedule can leave one rank idle
    # before the others (a rank that retires a timed-out request alone, as the
    # executor's fetch notes), so the ranks would not enter the idle vote together.
    if (
        executor._benchmark_sweep
        and executor.is_benchmark_disagg
        and not executor.enable_attention_dp
    ):
        raise ValueError(
            "Idle notification does not support a benchmark request schedule without attention DP"
        )
    _validate_speculative_progress(executor)
    # Synchronous item scheduling has no independent wakeup source. Preserve
    # enabled model features, but reject inconsistent scheduler ownership.
    engine = executor.model_engine
    enabled = executor._mm_encoder_item_scheduling_enabled
    scheduler = engine._mm_item_scheduler
    if (
        type(enabled) is not bool
        or engine.mm_encoder_item_scheduling_enabled is not enabled
        or (enabled and type(scheduler).__name__ != "MultimodalItemScheduler")
        or (not enabled and scheduler is not None)
    ):
        raise ValueError("Inconsistent multimodal item scheduling state")


# A node wake value is a whole notice in the group's one 32-bit word, so a
# follower reads its epoch, ready bit and count with a single load: bit 0 is
# the ready bit, bits 1-8 the epoch modulo _NODE_NOTICE_EPOCHS, and bits 9-29
# the count plus one, where 0 means the count follows by the resumed count
# collective. The protocol never has more than one notice outstanding (the next
# idle vote's allgather fences each one), and the epoch advances once per notice,
# so the epoch field only has to tell consecutive notices apart. Values stay
# within [1, 2**30].
_NODE_NOTICE_EPOCHS = 1 << 8
_NODE_NOTICE_COUNT_SHIFT = 9
_NODE_NOTICE_COUNT_CODES = 1 << 21
NODE_NOTICE_MAX_COUNT = _NODE_NOTICE_COUNT_CODES - 2


def _node_notice(epoch: int, ready: bool, count: int | None) -> int:
    """Encode an idle notice as a :class:`NodeWakeGroup` value."""
    code = 0 if count is None else count + 1
    if not 0 <= code < _NODE_NOTICE_COUNT_CODES:
        raise ValueError("Idle-request count does not fit a node notice")
    return 1 + int(ready) + 2 * (epoch % _NODE_NOTICE_EPOCHS) + (code << _NODE_NOTICE_COUNT_SHIFT)


def _node_notice_decode(value: int, epoch: int) -> tuple[int, bool, int | None]:
    """Decode the node notice for ``epoch``, or raise if it is another epoch's."""
    bits = value - 1
    if (
        not 0 <= bits < _NODE_NOTICE_COUNT_CODES << _NODE_NOTICE_COUNT_SHIFT
        or (bits >> 1) % _NODE_NOTICE_EPOCHS != epoch % _NODE_NOTICE_EPOCHS
    ):
        raise ValueError("Out-of-order idle-request notification")
    code = bits >> _NODE_NOTICE_COUNT_SHIFT
    return epoch, bool(bits & 1), None if code == 0 else code - 1


# The transports remote followers may use, by TLLM_MPI_IDLE_NOTIFICATION_REMOTE
# value, most preferred first. Each rank's value restricts the group's choice;
# none forces a transport. A transport that any rank cannot set up leaves the
# next one, and ZeroMqQueue ("zmq", the empty tuple) is always the last resort.
_REMOTE_TRANSPORTS = {
    "auto": ("rdma", "tcp"),
    "rdma": ("rdma",),
    "tcp": ("tcp",),
    "zmq": (),
}
_REMOTE_ORDER = ("rdma", "tcp")
# Each switch's allowed values, and the name its error message gives it.
_SWITCHES = {
    "TLLM_MPI_IDLE_NOTIFICATION": ("selection", ("auto", "0", "1")),
    "TLLM_MPI_IDLE_NOTIFICATION_REMOTE": ("remote transport", tuple(_REMOTE_TRANSPORTS)),
    "TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP": ("front-end socket notices", ("0", "1")),
}
# The leader's switches, read on every rank, and their defaults. Every rank
# takes the leader's values: the group allows the front end for socket notices
# or does not.
_WAKE_SWITCHES = (("TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP", "0"),)
# The counts the leader seals each remote follower's notice for before it
# blocks in its idle fetch (the wake group's send): requests
# arrive one or a few at a time after an idle wait.
_PRESEALED_COUNTS = (None, 0, 1, 2, 3)
# A follower's socket failure when the leader's connection to it would leave
# from a front-end, management or storage path.
_LEADER_PATH = "the leader's path to it is a never path"
# Bounds on one transport's setup: every follower's admission, and each
# connection the leader makes; the RDMA hello's delivery; a completed loop's
# flush of the leader's queued notices before it closes; and, in a group with
# RDMA followers, that loop's wait for every rank before any closes (the
# leader's flush plus the ranks' skew), checked every millisecond.
_REMOTE_SETUP_S = 10.0
_REMOTE_DIAL_S = 2.0
_REMOTE_HELLO_S = 2.0
# ZeroMqQueue's setup hello: the leader puts it on each remote follower's queue,
# and the follower must take it within _REMOTE_HELLO_S before the group commits.
_ZMQ_HELLO = "trtllm-idle-notification-hello"
# The measure's bound beyond its probe gaps (remote_wake.MEASURE_STEPS of them): the round trips,
# 20-30 ms at NIQL's defaults, and the ranks' skew.
_REMOTE_MEASURE_S = 2.0
_REMOTE_FLUSH_S = 1.0
_REMOTE_MEET_S = 2.0
_REMOTE_MEET_POLL_S = 0.001
# How long the ranks that MPI refused the split by node meet before they keep the existing wait. A
# runtime without the split refuses it on every rank, and they all arrive at once; MPI in error may
# refuse it on some ranks only, while the others still wait in the split.
_SPLIT_MEET_S = 10.0
# One remote follower's channel at one end: the follower's rank, the channel and its MAC key.
_Link = tuple[int, remote_wake.Channel, bytes]
# Barriers that a rank did not reach in time: a teardown meeting, or the meeting
# of the ranks that MPI refused the split by node. They stay referenced for the
# process's life: MPI forbids freeing a nonblocking collective's request before
# it completes.
_UNMET_MEETINGS: list[MPI.Request] = []
# Each group's private communicator, never freed: MPI defines its free as
# collective, and a teardown meeting has a deadline, so a rank that gave up
# waiting cannot know whether another rank saw the meeting complete. No rank
# frees it alone; MPI_Finalize releases it with the process.
_RETAINED_COMMS: list[MPI.Comm] = []


class IdleNotificationUndelivered(RuntimeError):
    """The leader could not deliver a notice that a remote follower may still be waiting for.

    Either its send of the notice failed, or a completed loop could not
    confirm its last notices: not every rank reached teardown either, and one
    more look after the meeting still found them unconfirmed. A same-node wake
    that fails after the notice went out counts as a failed send: the failed
    loop closes the remote channels without confirming it. The error that
    ends the leader's loop does not reach such a follower, so the executor
    treats this error as a crashed loop whose kill does not stand down once a
    client has the error, and the world ends instead of leaving the follower
    parked.
    """


def _zmq_queue_limits() -> dict[int, int]:
    """The notification queues' ZeroMQ limits, set before each queue binds or connects.

    A follower's bound queue accepts a new peer whenever the leader's
    connection is down, and ZeroMqQueue checks a frame's HMAC only when it is
    read. The limits bound each frame's size and the number of whole messages
    queued, not a multipart message, which ZeroMQ queues frame by frame until it
    is complete: a peer without the key that reaches a follower's listener can
    grow its queue with one unending message, and HMAC rejects a message only
    once it is complete. The leader puts
    one frame at a time on a follower's queue: the setup hello, then one notice
    per idle epoch, each fenced by the next idle vote's allgather. One queued
    frame therefore holds every legitimate backlog. The largest legitimate
    frame is the hello or a notice with a count of at most
    NODE_NOTICE_MAX_COUNT and an epoch within 64 bits (it advances once per
    notice), as ZeroMqQueue encodes it for ``put``. ZeroMQ disconnects a peer
    whose frame is larger before buffering it. The leader never reads its own
    queues, which have the same limits and the same gap: a peer at a follower's
    address could queue one whole message there, or grow the queue with one
    unending message.
    """
    import zmq

    from tensorrt_llm.executor.ipc import ZeroMqQueue

    largest = max(
        ZeroMqQueue.encoded_size(frame)
        for frame in (_ZMQ_HELLO, (2**64 - 1, True, NODE_NOTICE_MAX_COUNT))
    )
    return {zmq.RCVHWM: 1, zmq.MAXMSGSIZE: largest}


# The notification queues' TCP keepalive: the timing of NIQL's own TCP endpoints (tcp_tune in
# niql_remote.c). An idle connection whose peer or path is gone then fails within about two minutes
# (60 s of silence, then six probes 10 s apart). The kernel sends the probes: no thread wakes.
# Keepalive probes only an idle connection: one with a notice in flight fails instead when the
# kernel's retransmissions of it run out (tcp_retries2, about 15 minutes by default).
_ZMQ_KEEPALIVE_IDLE_S = 60
_ZMQ_KEEPALIVE_INTVL_S = 10
_ZMQ_KEEPALIVE_CNT = 6


def _zmq_queue_options() -> dict[int, int]:
    """The notification queues' ZeroMQ options, set before each queue binds or connects.

    The limits (:func:`_zmq_queue_limits`), and TCP keepalive on both ends. ZeroMQ reconnects a
    lost TCP connection without reporting it, and without keepalive a connection whose peer or path
    is gone stays open while nothing is sent: a follower parked on it would wait forever. With
    keepalive the kernel ends such a connection, and the follower's watch (:class:`_LeaderWatch`)
    sees it end, as a TCP channel's follower sees its connection close.
    """
    import zmq

    return {
        **_zmq_queue_limits(),
        zmq.TCP_KEEPALIVE: 1,
        zmq.TCP_KEEPALIVE_IDLE: _ZMQ_KEEPALIVE_IDLE_S,
        zmq.TCP_KEEPALIVE_INTVL: _ZMQ_KEEPALIVE_INTVL_S,
        zmq.TCP_KEEPALIVE_CNT: _ZMQ_KEEPALIVE_CNT,
    }


class _LeaderWatch:
    """A ZeroMqQueue follower's watch on its leader's connection.

    ZeroMQ reconnects a lost TCP connection in place of reporting it, so a notice written to a
    connection that then breaks is lost, and the parked follower would wait for it forever. A TCP
    channel's follower instead sees its connection close and ends its loop with an error. This
    watch gives a ZeroMqQueue follower the same end. It is pyzmq's monitor of the queue's socket
    (``get_monitor_socket``), opened before the follower's address goes out, which reports each
    connection the socket accepts and each one that ends, by its file descriptor.

    - :meth:`pin` records the leader's connection once its hello has arrived: it must be the only
      one the socket has accepted, and still open. A raw TCP connection from another peer that
      closes later also reports its end, so a watch that could not tell the leader's connection
      apart could not tell its end either. A hello names no connection, so the watch refuses
      whenever another connection came, or one ended, before the pin: had the leader's connection
      ended after its hello, another peer's could be the only one open.
    - :meth:`receive` waits for the next frame in one untimed poll on the queue's socket and the
      monitor, so nothing wakes while the group is idle. Frames pass only through the queue's own
      ``poll`` and ``get``, so its HMAC check stays. Once the leader's connection has ended, it
      raises ConnectionError, after any frame that arrived before that end.
    - :meth:`close` stops the monitor, then closes it, before the queue closes: the queue's close
      terminates its context, which waits for every socket in it, the monitor's too.

    Another peer's connection does not end the loop: the bound PAIR refuses it while the leader
    holds the queue, and its end is not the leader's.
    """

    def __init__(self, queue: ZeroMqQueue) -> None:
        import zmq

        self._queue = queue
        self._monitor: zmq.Socket = queue.socket.get_monitor_socket(
            zmq.EVENT_ACCEPTED | zmq.EVENT_DISCONNECTED
        )
        # The connections accepted and not yet ended, by file descriptor, oldest first.
        self._open: list[int] = []
        # How many connections the socket accepted, and how many ended, so far.
        self._accepted = 0
        self._ended = 0
        self._leader: int | None = None
        self._lost = False
        self._poller: zmq.Poller | None = None

    def _read(self) -> None:
        """Take each event the monitor holds, without waiting."""
        import zmq
        from zmq.utils.monitor import recv_monitor_message

        while self._monitor.poll(0):
            event = recv_monitor_message(self._monitor)
            fd = event["value"]
            if event["event"] == zmq.EVENT_ACCEPTED:
                self._open.append(fd)
                self._accepted += 1
            elif event["event"] == zmq.EVENT_DISCONNECTED:
                self._ended += 1
                # A descriptor is open once at a time, so the leader's end is the first end
                # of its descriptor after the pin; the kernel may reuse it afterwards.
                self._lost = self._lost or fd == self._leader
                if fd in self._open:
                    self._open.remove(fd)

    def pin(self) -> str | None:
        """Record the leader's connection, once its hello has arrived: the only connection the socket
        has accepted, and still open.

        Returns:
            None, or why the leader's connection cannot be told apart: how many connections were
            accepted, and how many ended, by then.
        """
        self._read()
        if self._accepted != 1 or self._ended:
            return (
                f"{self._accepted} connections accepted and {self._ended} ended at its hello, "
                "not 1 and 0"
            )
        self._leader = self._open[0]
        return None

    def receive(self) -> object:
        """The next frame that passes the queue's HMAC check, waiting without a bound.

        Raises:
            ConnectionError: The leader's connection ended, and no frame came before that end.
        """
        import zmq

        if self._poller is None:
            self._poller = zmq.Poller()
            self._poller.register(self._queue.socket, zmq.POLLIN)
            self._poller.register(self._monitor, zmq.POLLIN)
        while True:
            # The monitor first: a frame that came before the end is in the queue by the time
            # the end is reported, so it is still taken.
            self._read()
            if self._queue.poll(0):
                return self._queue.get(timeout=0)
            if self._lost:
                raise ConnectionError(
                    "MPI idle notification: the leader's ZeroMqQueue connection ended"
                )
            self._poller.poll()

    def close(self) -> None:
        """Stop the monitor and close it, before the queue closes."""
        try:
            self._queue.socket.disable_monitor()
        finally:
            self._monitor.close(linger=0)


def _error_name(error: OSError) -> str:
    """A short, address-free description of a setup error."""
    return (
        errno.errorcode.get(error.errno, type(error).__name__)
        if error.errno
        else type(error).__name__
    )


def _setup_failure(error: OSError, topology: remote_wake.Topology | None = None) -> str:
    """A short, address-free description of an RDMA setup error.

    With no fabric card for the rank, NIQL's nearest miss from its
    ``topology`` follows: ``not-fabric (default-route)`` when the closest card
    carries the default route, else ``not-fabric: no fabric evidence found``
    (no card is InfiniBand, a RoCE device in a VRF, or listed by the job).
    """
    if isinstance(error, remote_wake.RdmaUnavailable):
        if error.reason != "not-fabric":
            return error.reason
        if (
            topology is not None
            and topology.choice is None
            and topology.why not in ("ok", "not-fabric")
        ):
            return f"not-fabric ({topology.why})"
        return "not-fabric: no fabric evidence found"
    return _error_name(error)


def _remote_candidates(values: Sequence[str]) -> tuple[str, ...]:
    """The transports that every rank's ``TLLM_MPI_IDLE_NOTIFICATION_REMOTE`` value allows, in order."""
    return tuple(t for t in _REMOTE_ORDER if all(t in _REMOTE_TRANSPORTS[v] for v in values))


def _check_switch(name: str, values: Sequence[str], where: str = "") -> None:
    """Raise ``ValueError`` unless every one of ``values`` is allowed for the switch ``name``."""
    what, allowed = _SWITCHES[name]
    if any(value not in allowed for value in values):
        choices = f"{', '.join(allowed[:-1])} or {allowed[-1]}"
        raise ValueError(f"Idle notification {what} must be {choices}{where}")


def _meet(comm: MPI.Comm, until: float) -> MPI.Request | None:
    """Wait until every rank of ``comm`` has arrived, or until ``until``.

    MPI has no barrier with a time limit, so this tests a nonblocking one and
    sleeps between tests. It runs at most twice per executor: where MPI refused
    the split by node at setup, and when a completed loop tears down.

    Args:
        comm: The group's communicator.
        until: The ``time.monotonic()`` deadline.

    Returns:
        ``None`` once every rank has arrived; else the barrier's outstanding
        request, which the caller keeps (``_UNMET_MEETINGS``).

    Raises:
        RuntimeError: MPI failed the barrier (mpi4py's ``MPI.Exception``).
    """
    request = comm.Ibarrier()
    while not request.Test():
        if time.monotonic() >= until:
            return request
        time.sleep(_REMOTE_MEET_POLL_S)
    return None


def _address_map_entry() -> ipaddress.IPv4Address:
    """This host's entry in ``TLLM_MPI_IDLE_NOTIFICATION_ADDRESSES``, keyed by its short host name.

    Raises:
        KeyError: There is no map, or it has no entry for this host.
        TypeError: The map is not an object, or the entry is not a string.
        ValueError: The map is not JSON, or the entry is not an IPv4 address.
    """
    address = json.loads(os.environ["TLLM_MPI_IDLE_NOTIFICATION_ADDRESSES"])[
        socket.gethostname().split(".")[0]
    ]
    if not isinstance(address, str):
        raise TypeError("The address map's entry is not a string")
    return ipaddress.IPv4Address(address)


def _merge_failures(
    outcome: Sequence[tuple[str | None, dict[int, str]]], followers: Sequence[int]
) -> dict[int, str]:
    """Every follower's failure from an allgather of each rank's ``(own failure, leader's per follower)``.

    Where both sides failed, the leader's reason is kept, as rank order kept it
    before: it names the cause (the connection refused, the hello not
    delivered), where the follower only saw its consequence (a timeout).
    """
    failed: dict[int, str] = {}
    for follower in followers:
        own = outcome[follower][0]
        if own is not None:
            failed[follower] = own
    failed.update((f, why) for f, why in outcome[0][1].items() if f in followers)
    return {follower: failed[follower] for follower in followers if follower in failed}


def _close_logged(close: Callable[[], object], what: str) -> None:
    """Run one step of a cleanup that must go on (``what``'s close), logging an OSError it raises.

    The next link or domain still closes, and the error that led to the
    cleanup, if there is one, is the one that goes on.
    """
    try:
        close()
    except OSError as error:
        from tensorrt_llm.logger import logger

        logger.warning(f"MPI idle notification: {what}'s close ({error})")


def _close_unagreed(
    links: list[_Link],
    agreed: set[int],
    domains: Sequence[remote_wake.RdmaDomain | remote_wake.TcpDomain],
) -> None:
    """Close each link whose follower did not agree (all of them if a setup raised), in place.

    A channel's domain closes with its last channel; each domain left without
    one (its channel failed to open) closes too. Closing twice is harmless. A
    close that fails is logged and the rest still close (:func:`_close_logged`),
    so a setup's own error, if there is one, is the one that goes on.
    """
    for follower, channel, _ in links:
        if follower not in agreed:
            _close_logged(channel.close, "a link")
    links[:] = [item for item in links if item[0] in agreed]
    for domain in domains:
        _close_logged(domain.release, "a domain")


def _leader_rdma_domain(address: str | None, card: tuple[str, int]) -> remote_wake.RdmaDomain:
    """The leader's sending domain on its ``card``: the device and port :func:`_leader_card` named.

    A RoCE card without a v2 GID for ``address`` takes its first RoCE v2 IPv4
    GID. There is no other fallback: the leader never sends from a card other
    than the one its rail match named, nor from another port of its device.
    """
    device, port = card
    try:
        return remote_wake.RdmaDomain(address, receiver=False, device=device, port=port)
    except remote_wake.RdmaUnavailable as error:
        if error.reason != "no-gid" or address is None:
            raise
    return remote_wake.RdmaDomain(None, receiver=False, device=device, port=port)


# Cards the leader never sends from: down or without an address, excluded by a never rule (a default
# route, a file system's server, LNet) or with more network device names than NIQL can check
# against those rules (NIQL_REMOTE_X_NAMES_FULL), or left out by an operator's or the job's device
# list.
_NOT_A_LEADER_CARD = (
    "down",
    "no-address",
    "default-route",
    "storage",
    "lnet",
    "names-full",
    "not-listed",
    "not-job-listed",
)


def _leader_rail_card(
    topology: remote_wake.Topology,
    device: str,
    link: str | None,
    vrf: str | None,
    port: int | None = None,
) -> remote_wake.Card | None:
    """The leader's card on a follower's rail: the follower's card is ``device``'s ``port``.

    The card of the same name and link layer (an adapter of one name is
    cabled to the same rail on every host, the convention NCCL's rail-matched
    channels rely on); of a device's ports that qualify, the one in the
    follower's VRF and of its port, else one in its VRF, else the one of its
    port, else the first. Else one of the same link layer in the same VRF.
    Only a card that is up with an address, that is a fabric card here (on
    either socket), one an operator's list names or one NIQL chose by
    elimination (tier 3, which serves TCP only), and that no never rule and no
    device list (the operator's or the job's) excludes. ``None``: no card
    here reaches that rail.
    """
    usable = [
        card
        for card in topology.cards
        if card.address is not None
        and card.why not in _NOT_A_LEADER_CARD
        and (card.fabric or card.tier > 0)
    ]
    named = [
        card for card in usable if card.device == device and (link is None or card.link == link)
    ]
    if named:
        return min(named, key=lambda card: (card.vrf != (vrf or ""), card.port != port))
    rail = [card for card in usable if card.link == link and card.vrf == (vrf or "")]
    if rail:
        return min(rail, key=lambda card: (card.tier == 0, card.tier, card.device))
    return None


def _leader_card(
    topology: remote_wake.Topology | None,
    device: str,
    link: str | None,
    vrf: str | None,
    port: int | None = None,
) -> tuple[str, int] | None:
    """The device and port of the leader's card on a follower's rail (:func:`_leader_rail_card`).

    Each port of a device is its own card, with its own never rules, so the
    leader opens the port it checked, not the device's first active one.
    ``None`` also without the leader's topology (it could not be read): then no
    card of the leader's is known to pass the never rules, and NIQL checks a
    named device only for an active port and a GID.
    """
    if topology is None:
        return None
    card = _leader_rail_card(topology, device, link, vrf, port)
    return None if card is None else (card.device, card.port)


# Why the leader sends no RDMA when its topology cannot be read (:func:`_leader_card`).
_NO_LEADER_CARDS = "the leader cannot read its cards"


def _no_rail_card(device: str, link: str | None, vrf: str | None) -> str:
    """Why the leader cannot reach a follower whose card is ``device`` from a card of its own."""
    return (
        f"the leader has no fabric card on its rail ({device}, "
        f"{link or 'link?'}{', vrf ' + vrf if vrf else ''})"
    )


def _route_source(peer: str) -> str:
    """The local IPv4 address the main routing table sends to ``peer`` from (nothing is sent).

    Raises:
        OSError: There is no route to ``peer``.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.connect((peer, 9))
        return probe.getsockname()[0]


def _rdma_devices() -> str | None:
    """``TLLM_MPI_IDLE_NOTIFICATION_RDMA_DEVICES``: device names that replace the fabric rule.

    Comma-separated, in order of preference, such as ``mlx5_0,mlx5_1``. Unset
    or empty: NIQL's rule (:func:`remote_wake.topology`).

    Raises:
        ValueError: A name is empty or holds a space.
    """
    value = os.environ.get("TLLM_MPI_IDLE_NOTIFICATION_RDMA_DEVICES", "").strip()
    if not value:
        return None
    names = value.split(",")
    if any(not name or any(c.isspace() for c in name) for name in names):
        raise ValueError(f"TLLM_MPI_IDLE_NOTIFICATION_RDMA_DEVICES must name devices: {value!r}")
    return ",".join(names)


def _card_line(rank: int, topology: remote_wake.Topology) -> str:
    """One rank's RDMA card line: its host, socket, GPU, every card and the choice and why."""
    return (
        f"MPI idle notification RDMA cards, rank {rank} on {socket.gethostname().split('.')[0]}: "
        f"{topology.line}"
    )


def _remote_followers_line(
    followers: Sequence[int],
    candidates: Sequence[str],
    uses: dict[int, str],
    reasons: dict[int, list[str]],
    cards: dict[int, str],
    tiers: dict[int, int],
    sending: dict[int, str],
) -> str:
    """Rank 0's line about its remote followers: the count on each transport, then each follower.

    For RDMA, the count also says how many followers are on each tier (1:
    their GPU's card; 2: another fabric card on their socket) and the cards
    the leader sends from. Then every follower's transport and why: an RDMA
    follower's card and tier; for another transport, why each earlier one
    failed for it. ``uses`` is empty when the whole group fell back to
    ZeroMQ, because the setting chose it or because a follower had no other
    path.
    """
    head = []
    for name in candidates:
        using = [follower for follower in followers if uses.get(follower) == name]
        if not using:
            continue
        detail = []
        if name == "rdma":
            count = Counter(tiers.get(follower, 0) for follower in using)
            detail = [f"tier {tier}: {n}" for tier, n in sorted(count.items()) if tier]
            count = Counter(sending[follower] for follower in using)
            detail.append(
                "the leader sends from "
                + ", ".join(f"{card} ({n})" for card, n in sorted(count.items()))
            )
        head.append(f"{name} {len(using)}" + (f" ({'; '.join(detail)})" if detail else ""))
    if not uses:
        stuck = [f for f in followers if candidates and len(reasons.get(f, ())) == len(candidates)]
        if not candidates:
            why = "TLLM_MPI_IDLE_NOTIFICATION_REMOTE=zmq"
        else:
            paths = " or ".join(candidates)
            why = (
                f"rank {stuck[0]} has no {paths} path"
                if len(stuck) == 1
                else f"ranks {', '.join(map(str, stuck))} have no {paths} path"
            )
        head = [f"zmq {len(followers)} ({why})"]
    each = []
    for follower in followers:
        name = uses.get(follower, "zmq")
        if name == "rdma":
            tier = tiers.get(follower, 0)
            text = f"rdma on {cards.get(follower, '?')}" + (f" (tier {tier})" if tier else "")
        else:
            why = "; ".join(reasons.get(follower, ()))
            if not why and name == "zmq" and candidates:
                why = "the group's fallback"
            elif not why and name != "zmq" and "rdma" not in candidates:
                why = "rdma not selected"
            text = name + (f" ({why})" if why else "")
        each.append(f"rank {follower}: {text}")
    return f"MPI idle notification remote followers: {', '.join(head)}; " + "; ".join(each)


def _leader_socket_source(
    topology: remote_wake.Topology | None,
    device: str,
    link: str | None,
    vrf: str | None,
    port: int | None = None,
    sockets: dict[tuple[str, int], tuple[str | None, str]] | None = None,
) -> tuple[str | None, str | None, tuple[str, int] | None, str | None]:
    """Where the leader's TCP connection to a follower whose address is on its card ``device`` leaves.

    From the leader's own card on that rail (:func:`_leader_rail_card`, for the
    follower's card's ``port``), at that card's IPv4 address
    (``remote_wake.card_socket``). ``sockets`` keeps one setup's lookups by
    card (device and port), so the followers on one card share its lookup.

    Returns:
        ``(address, vrf, card, None)``, with the VRF that holds the address on
        the card (``None`` without one; an InfiniBand card's is its IPoIB
        interface's, which its GID does not name) and the card, its device and
        port, which a domain bound to the address names
        (``remote_wake.TcpDomain``); ``(None, None, None, None)`` without the
        leader's topology (it could not be read), which connects by the main
        routing table; or ``(None, None, None, why)`` when no card of the
        leader's has an address on that rail.
    """
    if topology is None:
        return None, None, None, None
    card = _leader_rail_card(topology, device, link, vrf, port)
    if card is None:
        return None, None, None, _no_rail_card(device, link, vrf)
    if sockets is None:
        sockets = {}
    key = (card.device, card.port)
    if key not in sockets:
        sockets[key] = remote_wake.card_socket(card)
    address, vrf = sockets[key]
    if address is None:
        return None, None, None, f"the leader's {card.device} has no IPv4 address"
    return address, vrf or None, (card.device, card.port), None


def _checked_address(address: str, allow_frontend: bool) -> str | None:
    """Why a socket address is not one the TCP channel may use, or ``None`` if it is.

    It must not be loopback, unspecified or multicast, and its network device
    must meet none of NIQL's never rules (``remote_wake.refused_path``: no
    default route, no file system server behind it, not LNet's), unless
    ``allow_frontend`` allows the front end.
    """
    ip = ipaddress.IPv4Address(address)
    if ip.is_loopback or ip.is_unspecified or ip.is_multicast:
        return "not peer-reachable: loopback, unspecified or multicast"
    refused = remote_wake.refused_path(address, allow_frontend)
    if refused is not None:
        return f"on a never path: {refused}"
    return None


def _own_endpoint(
    gpu_pci: str | None, device: str, port: int, address: str
) -> tuple[remote_wake.Endpoint | None, str | None]:
    """One end's descriptor for NIQL's verdict on a TCP pair: its description of the card holding ``address``.

    The card is ``device``'s ``port``: another port of the device is a card of
    its own, with its own address and network device.

    Returns:
        ``(endpoint, None)``; or ``(None, why)`` when NIQL cannot describe the
        card, or describes another port, or describes it with another address
        than the channel's.
    """
    try:
        endpoint = remote_wake.describe(gpu_pci, device, port=port, local_ip=address)
    except (OSError, ValueError) as error:
        return None, f"no descriptor ({error})"
    if endpoint.port != port:
        return None, (
            f"its descriptor's card {endpoint.device or device} is port {endpoint.port}, "
            f"not its card's port {port}"
        )
    if endpoint.address != address:
        return None, (
            f"its descriptor's card {endpoint.device or device} holds "
            f"{endpoint.address or 'no address'}, not its socket address {address}"
        )
    return endpoint, None


def _leader_choice(
    topology: remote_wake.Topology | None,
    gpu_pci: str | None,
    card: tuple[str, str | None, str | None, int | None],
    data: bytes,
    address: str | None,
    described: dict[tuple[str, int, str], tuple[remote_wake.Endpoint | None, str | None]],
) -> tuple[remote_wake.Endpoint | None, remote_wake.PairChoice | None, str | None]:
    """The leader's side of NIQL's verdict on a TCP pair: its own descriptor on the follower's rail.

    The leader describes its card on the follower's rail (:func:`_leader_rail_card`,
    each card at its address once, each port of a device being a card of its own),
    whose address its channel to that follower connects from, and takes NIQL's
    verdict for the pair from both descriptors (``remote_wake.pair_choice``): the
    pin, and whether RDMA and TCP are both safe for it.

    Args:
        topology: The leader's card verdict.
        gpu_pci: The leader's GPU.
        card: The follower's card: its device, link layer, VRF and port.
        data: The follower's descriptor.
        address: The leader's own address on that rail.
        described: The leader's descriptors so far, by card (device and port) and address.

    Returns:
        ``(source, choice, None)``, or ``None`` in place of what is missing,
        with why.
    """
    rail = None if topology is None else _leader_rail_card(topology, *card)
    if rail is None or address is None:
        return None, None, "the leader: no card on the follower's rail"
    key = (rail.device, rail.port, address)
    if key not in described:
        described[key] = _own_endpoint(gpu_pci, rail.device, rail.port, address)
    source, note = described[key]
    if source is None:
        return None, None, f"the leader: {note}"
    try:
        choice = remote_wake.pair_choice(source, remote_wake.Endpoint.from_bytes(data))
    except (OSError, ValueError) as error:
        return source, None, f"no verdict ({error})"
    return source, choice, None


def _pin_state(
    choice: remote_wake.PairChoice | None, info: dict[str, object], note: str | None
) -> tuple[bool, str]:
    """One end's TCP pin outcome for a pair: ``(at INFO, words)``.

    Pinned as the verdict says: DEBUG. Unpinned with a reason, a gate that
    declined, a setup that fell back (NIQL's reason, ``info``'s
    ``tcp_pin_why``) or no verdict at all: INFO, as is an unpinned pair whose
    TCP leaves by another port than its card's.
    """
    if choice is None:
        return True, f"unpinned (no verdict: {note})"
    if choice.pin == 1:
        if info["tcp_pin"] == 1:
            return False, "pinned"
        return True, f"unpinned (fell back: {info['tcp_pin_why']})"
    what = "declined" if choice.pin < 0 else "off"
    return choice.pin < 0 or choice.off_card, f"unpinned ({what}: {choice.why} at {choice.end})"


def _listener_ports(channel: remote_wake.Channel) -> tuple[int, int]:
    """A follower's TCP channel's listener ports, ``(plain, pinned)``; 0 where it has none.

    Raises:
        OSError: NIQL cannot report them.
    """
    info = channel.info()
    return int(info["tcp_port"]), int(info["tcp_pin_port"])


def _port_refusal(
    address: str,
    source: str | None,
    vrf: str | None,
    ports: tuple[int, int],
    device: str | None,
    pin_source: str | None,
    strict: bool,
    allow_frontend: bool,
) -> tuple[str | None, str | None, str | None]:
    """Why the leader may not dial a follower's listeners, judged by the ports they listen on.

    The early screen runs before the follower's sockets have ports, and policy
    routing can pick a route by destination port, so the listeners the leader
    dials are screened again with their ports, and only this screen refuses a
    pair by its route: the plain one (from ``source``, bound inside ``vrf``
    where it has one, as the early screen) unless the pair is strict, and the
    pinned one where the pair pins. ``device`` is the pin's
    device: ``""`` where the leader's VRF pins its end, ``None`` where the
    pair does not pin. The pinned listener is screened as NIQL dials it: from
    ``pin_source``, the card's address that the pinned socket binds, through
    that device, or for a VRF's pin, inside ``vrf``. A strict pair (always
    pinned by a device) whose follower offers no pinned listener is left to
    NIQL, whose strict dial then refuses with no connection at all. A pair
    that may fall back to its plain path is dialed unpinned when only its
    pinned listener is refused: NIQL would otherwise dial that listener first
    and fail. When only its plain listener is refused, it is dialed on its
    pinned listener alone, strict, as the early screen does for a refused
    main-table route.

    Returns:
        ``(refused, unpinned, plain_refused)``: why the pair may not be dialed
        at all (``None``: it may); why its pinned listener may not be
        (``None``: it may, or the pair dials none); and why its plain listener
        may not be where its pinned one may (``None`` otherwise): the leader
        then dials that pair strict.
    """
    plain, pinned = ports
    if strict:
        if not pinned:
            return None, None, None
        why = remote_wake.refused_egress(
            address, pin_source, allow_frontend, oif=device, port=pinned
        )
    elif not plain:
        return f"{_LEADER_PATH} (its listener's port is unknown)", None, None
    else:
        if vrf:
            why = remote_wake.refused_egress(address, source, allow_frontend, oif=vrf, port=plain)
        else:
            why = remote_wake.refused_egress(address, source, allow_frontend, port=plain)
        if device is not None and pinned:
            # From the card's address, through the pin's device or inside the VRF that pins it.
            pin_why = remote_wake.refused_egress(
                address, pin_source, allow_frontend, oif=device or vrf, port=pinned
            )
            if why is None:
                unpinned = None if pin_why is None else f"the pinned listener's route: {pin_why}"
                return None, unpinned, None
            if pin_why is None:
                return None, None, why
    refused = None if why is None else f"{_LEADER_PATH} by the port it listens on ({why})"
    return refused, None, None


def _queue_port_refusal(endpoint: str, allow_frontend: bool) -> str | None:
    """Why the leader may not dial a follower's ZeroMqQueue, judged by the port it took, or None.

    The fallback's early screen runs before the follower binds its queue, so its
    route lookup carries no port, and policy routing can pick a route by
    destination port: the leader's dial to ``endpoint`` (``tcp://address:port``)
    is screened again with the port, as the TCP channel's is (:func:`_port_refusal`).
    """
    try:
        parts = urllib.parse.urlsplit(endpoint)
        host, port = parts.hostname, parts.port
    except ValueError:
        host = port = None
    if not host or not port:
        return f"{_LEADER_PATH} (its queue's port is unknown)"
    why = remote_wake.refused_egress(host, None, allow_frontend, port=port)
    return None if why is None else f"{_LEADER_PATH} by the port it listens on ({why})"


def _lost_pin(refused: str | None, channel: remote_wake.Channel) -> str | None:
    """Why a pair that may use only its pinned path cannot be served, or ``None``.

    ``refused`` is the screen's refusal of the pair's plain path (``None``: no
    such pair). NIQL's plain connection after a pin fails at setup takes that
    path, so the pair is served only if NIQL reports it pinned.
    """
    if refused is None:
        return None
    try:
        info = channel.info()
    except OSError as error:
        return f"its pin state: {_error_name(error)}"
    if info["tcp_pin"] == 1:
        return None
    return f"its pin fell back ({info['tcp_pin_why']}), and {_LEADER_PATH} ({refused})"


def _log_at(text: str, info: bool) -> None:
    from tensorrt_llm.logger import logger

    (logger.info if info else logger.debug)(text)


def _measure_state(measured: remote_wake.Measured) -> tuple[bool, str]:
    """A measured pair's outcome for its line: ``(at INFO, words)``.

    With a verdict, both medians, the transport chosen and why: DEBUG. Without
    one, why not: INFO, since the pair is then set up again on RDMA alone.
    """
    if measured.choice is None:
        why = os.strerror(-measured.status) if measured.status < 0 else measured.why
        return True, f"no measure verdict ({why}); set up again on rdma alone"
    words = (
        f"measured rdma {measured.rdma_ns / 1e3:.0f} µs vs tcp {measured.tcp_ns / 1e3:.0f} µs, "
        f"chose {measured.choice}"
    )
    if measured.why == "tie":
        words += " (within the tie band, which rdma keeps)"
    return False, words


def _agree_measures(
    comm: MPI.Comm,
    rank: int,
    measured: Sequence[int],
    mine: dict[int, remote_wake.Measured] | remote_wake.Measured | None,
) -> dict[int, remote_wake.Measured]:
    """Each measured follower's verdict, the same on every rank (one allgather).

    The leader contributes its verdict for each pair, and each measured
    follower its own answer. A pair keeps its verdict only when both its ends
    hold it; otherwise it has none, whatever either end saw (a reply or the
    verdict lost on its way), so every rank's view of the group's transports
    (and whether its completed loops meet) stays agreed. All ranks call it
    together.
    """
    everyone = comm.allgather(mine)
    verdicts = everyone[0] or {}
    agreed: dict[int, remote_wake.Measured] = {}
    for follower in measured:
        verdict, answer = verdicts.get(follower), everyone[follower]
        if verdict is not None and answer is not None and verdict.choice == answer.choice:
            agreed[follower] = verdict  # the same verdict at both ends, or none at either
            continue
        # The ends disagree: one end's call failed where the other's did not.
        failed = next((m for m in (verdict, answer) if m is not None and m.choice is None), None)
        agreed[follower] = remote_wake.Measured(
            None,
            "failed",
            (0 if failed is None else failed.status) or -errno.EPROTO,
            0,
            0,
            "the two ends disagree" if failed is None else failed.line,
        )
    return agreed


class _SocketAddress(NamedTuple):
    """A remote follower's socket address (:func:`_follower_address`).

    ``address`` is ``None`` when it has none, and ``note`` says why. ``card``
    holds the address (``None`` for the front-end opt-in's), and ``vrf`` is
    the VRF that holds the address on that card (``remote_wake.card_socket``:
    its RoCE GID's, or its IPoIB interface's, which an InfiniBand GID does not
    name), which its TCP channel binds in when only the VRF holds the address.
    ``choice`` is the card NIQL's rule gives the rank for RDMA, whatever its
    socket address.
    """

    address: str | None
    note: str | None
    card: remote_wake.Card | None
    vrf: str | None
    choice: remote_wake.Card | None


def _follower_address(
    rank: int,
    leader_host: str | None,
    gpu_pci: str | None,
    rdma_devices: str | None,
    allow_frontend: bool = False,
) -> _SocketAddress:
    """A remote follower's socket address, by the card verdict that gives it its RDMA card.

    NIQL's rule for the rank's GPU (``remote_wake.topology``) admits the cards
    on its GPU's socket and chooses one, as for RDMA. On a host where no card
    has fabric evidence, it may choose a RoCE port by elimination (tier 3):
    RDMA takes no such card, but its address serves TCP, where the leader's
    connection and hello at setup check each follower. The rank's address is
    then the first of these that :func:`_checked_address` passes:

    1. Its entry in ``TLLM_MPI_IDLE_NOTIFICATION_ADDRESSES``, an optional
       operator's override: only if a card the rule admits for this rank
       holds it (the chosen card, or another fabric card on its GPU's socket).
       Otherwise the entry is refused, and the rank's line says why.
    2. Its card's IPv4 address (``remote_wake.card_socket``): its RoCE GID's,
       or the one NIQL describes its port with (its IPoIB interface's).
    3. Only with ``allow_frontend`` (``TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP=1``),
       the address its host routes to the leader's host from, which may be
       the front end, never where the front end is LNet's.

    Without a card and that opt-in, the rank has no socket address: it never
    falls back to the front end. Ranks on one host whose GPUs sit on different
    sockets get their own cards' addresses. The rank logs its address and its
    source at DEBUG, or at INFO with each reason when something fell back: an
    unusable or refused map entry, or no card (the front-end opt-in). A local
    check is no proof that the leader reaches the address; the setup's
    connection is.
    """
    from tensorrt_llm.logger import logger

    misses: list[str] = []
    entry = None
    try:
        entry = str(_address_map_entry())
    except KeyError:
        pass
    except (TypeError, ValueError) as error:
        misses.append(f"its address-map entry is unusable ({error})")
    try:
        found = remote_wake.topology(gpu_pci, local_ip=entry, devices=rdma_devices)
    except OSError as error:
        found = None
        no_card = f"no card verdict ({error})"
    else:
        no_card = f"no fabric card for its GPU ({found.why})"
    choice = None if found is None else found.choice

    def chosen(
        address: str, source: str, card: remote_wake.Card | None, vrf: str | None
    ) -> _SocketAddress:
        # INFO only when the line carries a reason something fell back; otherwise DEBUG.
        (logger.info if misses else logger.debug)(
            f"MPI idle notification: rank {rank}'s socket address is {address}, from {source}"
            + (f"; its card is in VRF {vrf}" if vrf else "")
            + "".join(f"; {miss}" for miss in misses)
        )
        return _SocketAddress(address, None, card, vrf, choice)

    if entry is not None:
        held = None if found is None else remote_wake.card_holding(found, entry)
        card, vrf = (None, "") if held is None else held
        if found is None:
            why = "no card verdict"
        elif card is None:
            why = "not a card's GID or its IPoIB interface's first address"
        elif not card.tier:
            why = f"on {card.device}, not this rank's card: {card.why}"
        else:
            why = _checked_address(entry, False)
        if why is None:
            return chosen(
                entry,
                f"its address-map entry, on its card {card.device} (tier {card.tier})",
                card,
                vrf or None,
            )
        misses.append(f"its address-map entry {entry} is refused ({why})")
    if choice is None:
        misses.append(no_card)
    else:
        address, vrf = remote_wake.card_socket(choice)
        if address is None:
            misses.append(f"its card {choice.device} has no IPv4 address")
        else:
            why = _checked_address(address, False)
            if why is None:
                return chosen(
                    address,
                    f"its card {choice.device} (tier {choice.tier})",
                    choice,
                    vrf or None,
                )
            misses.append(f"its card {choice.device}'s address {address} is {why}")
    if allow_frontend:
        try:
            if leader_host is None:
                raise ValueError("the leader's host is unknown")
            leader_ip = socket.gethostbyname(leader_host)
            address = _route_source(leader_ip)
        except (ValueError, OSError) as error:
            misses.append(f"no route to the leader's host ({error})")
        else:
            route = f"its route to the leader's host {leader_host} ({leader_ip})"
            why = _checked_address(address, True)
            if why is None:
                # The main table's route: not in a VRF.
                return chosen(
                    address,
                    f"{route}, under TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP=1",
                    None,
                    None,
                )
            misses.append(f"{route} leaves from {address}, which is {why}")
    else:
        misses.append("TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP=1 allows the front end")
    return _SocketAddress(None, "; ".join(misses), None, None, choice)


class _NodeSplitUnavailable(RuntimeError):
    """MPI cannot split the world by node (``MPI_COMM_TYPE_SHARED``)."""


def _close_node_group(group: NodeWakeGroup) -> None:
    """Close this rank's node wake group once the ranks have settled what comes next.

    A close that fails (rank 0's closing wake) has still released the mapping,
    so the error is logged and the caller goes on as the other ranks do.
    """
    try:
        group.close()
    except OSError as error:
        from tensorrt_llm.logger import logger

        logger.warning(f"MPI idle notification: the node wake group's close ({error})")


def _select_wake_tiers(
    comm: MPI.Comm, rank: int, eligible: bool
) -> tuple[list[WakeTier], NodeWakeGroup | None]:
    """Choose every rank's wake tier; all ranks must call this together.

    ``rank`` is this rank's place in ``comm``, and the tiers are ``comm``'s, by
    rank. Followers that share rank 0's node and attach to its node wake group get
    ``WakeTier.NODE``; every other rank gets ``WakeTier.REMOTE``. Rank 0
    unlinks the segment once its node's followers have tried to attach. If it
    cannot, it closes the group, and every follower gets ``WakeTier.REMOTE``
    and closes its attachment.

    Raises:
        _NodeSplitUnavailable: MPI refused the split by node, before any other
            collective of this call. An MPI error in a later collective
            propagates as it is.
    """
    from mpi4py import MPI

    group: NodeWakeGroup | None = None
    try:
        node = comm.Split_type(MPI.COMM_TYPE_SHARED, key=rank)
    except MPI.Exception as error:
        # A runtime without the split (local_mpi_comm in tensorrt_llm/_utils.py)
        # refuses it on every rank.
        raise _NodeSplitUnavailable(f"MPI cannot split by node ({error})") from error
    try:
        if 0 in node.allgather(rank):
            offer = None
            if rank == 0 and eligible and node.Get_size() > 1 and node_wake_supported():
                try:
                    group = NodeWakeGroup.create()
                except OSError:
                    group = None
                else:
                    offer = (group.name, group.nonce)
            # Ranks are keyed by world rank, so rank 0 is this node's root.
            offer = node.bcast(offer, root=0)
            if offer is not None and rank != 0 and eligible:
                try:
                    group = NodeWakeGroup.attach(*offer)
                except (OSError, ValueError):
                    group = None
            node.Barrier()
            if rank == 0 and group is not None:
                try:
                    group.unlink()
                except OSError as error:
                    from tensorrt_llm.logger import logger

                    logger.warning(
                        f"MPI idle notification: cannot remove the node wake group's name "
                        f"({error}); every follower uses the remote tier"
                    )
                    try:
                        group.close()
                    except OSError:
                        pass  # The close retried the removal; it still woke and released.
                    group = None
    finally:
        node.Free()
    # Each rank says whether it holds the group: rank 0 its own, a follower its attachment.
    held = comm.allgather(group is not None)
    tiers = [
        WakeTier.NODE if member != 0 and value and held[0] else WakeTier.REMOTE
        for member, value in enumerate(held)
    ]
    used = WakeTier.NODE in tiers if rank == 0 else tiers[rank] is WakeTier.NODE
    if group is not None and not used:
        # Rank 0's group without node followers, or an attachment to a group rank 0 gave up:
        # every rank already agreed on the tiers.
        _close_node_group(group)
        group = None
    return tiers, group


class IdleNotificationRuntime:
    """Own the private communicator and each worker's notification transport.

    Followers whose tier is ``WakeTier.NODE`` wait on rank 0's node wake
    group. Every other follower waits on its own channel, an RDMA queue pair
    or a TCP connection through NIQL, when the group can set one up for each
    of them (``remote``), and otherwise on its own authenticated
    ``ZeroMqQueue``.

    Args:
        comm: The private communicator; its collectives set up the transports.
            It stays referenced for the process's life (``_RETAINED_COMMS``).
        address: This rank's peer-reachable IPv4 address: a remote follower's
            socket address (:func:`_follower_address`: its card's, an
            address-map entry on a card admitted for it, or with the
            front-end opt-in the address its host routes to the leader's
            host from); the leader's own map entry, if any. On a RoCE card
            that has its GID, that GID is used. ``None`` on a remote follower
            that has none it may use: it then needs RDMA.
        tiers: Every rank's wake tier; ``None`` treats every follower as remote.
        node_group: Rank 0's node wake group, on its node's ranks.
        remote: The transports remote followers may use, most preferred
            first; ``ZeroMqQueue`` is used when none can be set up.
        send: The leader's send to remote followers on their own channels:
            ``"auto"`` seals the notices ahead, at the idle boundary, and sends
            them all, then the same-node value, in one call of NIQL's wake
            group (``remote_wake.NoticeFanout``) when the helper has one;
            ``"loop"``, and ``"auto"`` without the group, seal and send each
            follower's notice in turn. ``prepare_idle_notification`` takes
            ``"auto"``; ``"loop"`` lets a test take the second path directly.
        gpu_pci: This rank's GPU (``remote_wake.gpu_pci_address``), which picks
            a remote follower's RDMA card; ``None`` if unknown.
        rdma_devices: Device names that replace the fabric rule
            (``TLLM_MPI_IDLE_NOTIFICATION_RDMA_DEVICES``).
        address_note: Why a remote follower has no socket address, for its
            TCP setup's failure and the logs.
        addressless: The remote followers that have no socket address
            ``ZeroMqQueue`` can use (none, or one that only a VRF holds), the
            same on every rank: ``ZeroMqQueue`` cannot carry the group then.
        allow_frontend: Whether the leader's TCP connections may leave from
            the front end (``TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP=1``).
        card: The card that holds a remote follower's socket address, as
            ``(device, link layer, VRF, port)``: the leader connects to it
            from its own card on that rail. ``None`` when no card holds it (the
            front-end opt-in's address): the main routing table decides.
        measure: Whether a follower that both RDMA and TCP can serve safely
            gets both, timed against each other at setup, and keeps the
            faster. ``prepare_idle_notification`` turns it on; off keeps the
            static order (RDMA, then TCP).
    """

    def __init__(
        self,
        comm: MPI.Comm,
        address: str | None,
        tiers: Sequence[WakeTier] | None = None,
        node_group: NodeWakeGroup | None = None,
        remote: Sequence[str] = (),
        send: str = "auto",
        gpu_pci: str | None = None,
        rdma_devices: str | None = None,
        address_note: str | None = None,
        addressless: Iterable[int] = (),
        allow_frontend: bool = False,
        card: tuple[str, str, str, int] | None = None,
        measure: bool = False,
    ) -> None:
        self._comm = comm
        _RETAINED_COMMS.append(comm)
        self._measure = measure
        self._address = address
        self._address_note = address_note
        self._addressless = frozenset(addressless)
        self._allow_frontend = allow_frontend
        self._card = card
        self._gpu_pci = gpu_pci
        self._rdma_devices = rdma_devices
        self._tiers = tiers
        self._node_group = node_group
        self._send = send
        self._remote = tuple(remote)
        self.remote_transport: str | None = None
        """The remote followers' transport once a worker has set it up: a
        follower's own (``"rdma"``, ``"tcp"`` or ``"zmq"``); on the leader, the
        group's (``"rdma"``, ``"tcp"``, ``"rdma+tcp"`` when they mix, or
        ``"zmq"``); ``None`` when no follower is remote."""
        self.remote_fallbacks: dict[int, str] = {}
        """On the leader, why each follower that does not use RDMA does not."""
        self._rdma_tiers: dict[int, int] = {}
        self._rdma_cards: dict[int, str] = {}
        self.remote_info: dict[str, object] | None = None
        """On an RDMA follower, where its wake lands (``Channel.info``)."""
        # Whether the leader has sent its remote followers a notice that no idle vote completed
        # since (vote_completed): a remote follower may still wait for it.
        self._noticed = False

    def vote_completed(self) -> None:
        """Record that every rank completed an idle vote (:func:`can_park_idle_requests`).

        A rank enters the vote's allgather only after it took each notice sent
        before it, so no remote follower still waits for one of those: a
        completed loop's teardown confirms the leader's last notices, on its
        own links and on its ZeroMqQueues, only for a notice sent after the
        last vote.
        """
        self._noticed = False

    def _tier(self, rank: int) -> WakeTier:
        return WakeTier.REMOTE if self._tiers is None else self._tiers[rank]

    def _topology(self) -> remote_wake.Topology | None:
        """This rank's RDMA cards (``remote_wake.topology``), or ``None`` if they cannot be read."""
        try:
            return remote_wake.topology(
                self._gpu_pci, local_ip=self._address, devices=self._rdma_devices
            )
        except OSError:
            return None

    def _link(
        self,
        rank: int,
        wanted: Sequence[int],
        links: list[tuple[int, remote_wake.Channel, bytes]],
        peers: dict[int, bytes],
        blobs: list[bytes | None] | None,
        mine: str | None,
        led: dict[int, str],
        deadline: float,
        dial_s: float | None = None,
        pinned_only: dict[int, str] | None = None,
        dial_first: bool = False,
    ) -> dict[int, str]:
        """Connect the channels a setup opened, then prove each; all ranks call it together.

        ``links`` are the leader's ``(follower, channel, key)`` per follower,
        or this follower's own; on the leader, ``peers`` holds each follower's
        blob and ``blobs`` its own blob for each (``None`` where it failed
        for that follower: ``led`` says why, and the leader dials none of
        them, even one whose link is in ``links``). With ``dial_s``, each of the
        leader's connections has at most that long. ``pinned_only`` maps each
        follower whose pair may use only its pinned path to the screen's
        refusal of its plain one; where NIQL fell back to that path, either
        end fails the pair (:func:`_lost_pin`). Once both sides have
        connected, the leader sends each follower a sealed hello and waits for
        its delivery, and each follower checks its hello. Allgathers of every
        rank's outcome keep exactly the followers whose path delivered and
        authenticated; each of the others gets its reason.

        With ``dial_first`` (TCP), no follower takes its connection while
        the leader dials: the leader dials every follower first, the
        outcome allgather tells every rank which dials failed, and only
        then does each follower the leader reached take its connection,
        which waits in its listener with its admission token (NIQL's dial
        writes the token and awaits no reply). So a dial that fails costs
        the group that dial's time, not ``deadline``, and no follower waits
        for a connection the leader knows failed. Without it (RDMA), both
        ends connect before the allgather.

        Returns:
            Every follower of ``wanted`` that failed, with its reason, the
            same on every rank.
        """
        pinned_only = pinned_only or {}
        # No peer blob means the leader failed for this follower and reports why.
        peer = self._comm.scatter(blobs, root=0)
        takes = rank in wanted and mine is None and peer is not None

        def take(until: float) -> str | None:
            # This follower's end of its link, by ``until``: why it failed, or None.
            try:
                links[0][1].connect(peer, until)
            except OSError as error:
                return f"connect: {_error_name(error)}"
            return _lost_pin(pinned_only.get(rank), links[0][1])

        if takes and not dial_first:
            mine = take(deadline)
        elif rank == 0:
            for follower, channel, _ in links:
                if follower in led:
                    continue  # failed here before the scatter: it got no blob to connect to
                until = deadline if dial_s is None else min(time.monotonic() + dial_s, deadline)
                try:
                    channel.connect(peers[follower], until)
                except OSError as error:
                    refused = pinned_only.get(follower)
                    led[follower] = (
                        f"connect: {_error_name(error)}"
                        if refused is None
                        else f"its pinned connect failed ({_error_name(error)}), and "
                        f"{_LEADER_PATH} ({refused})"
                    )
                else:
                    lost = _lost_pin(pinned_only.get(follower), channel)
                    if lost is not None:
                        led[follower] = lost
        failed = _merge_failures(self._comm.allgather((mine, led)), wanted)
        if takes and dial_first and rank not in failed:
            # The leader reached this follower: its connection waits in the listener.
            mine = take(deadline if dial_s is None else min(time.monotonic() + dial_s, deadline))
        # The hello proves that each remaining path delivers and authenticates.
        hello = remote_wake.hello_record()
        if rank == 0:
            until = time.monotonic() + _REMOTE_HELLO_S
            sent = []
            for follower, channel, key in links:
                if follower in failed:
                    continue
                try:
                    channel.send(remote_wake.seal(key, hello))
                except OSError as error:
                    led[follower] = f"hello: {_error_name(error)}"
                else:
                    sent.append((follower, channel))
            for follower, channel in sent:
                if not channel.flush(until):
                    led[follower] = "hello not delivered"
        elif rank in wanted and rank not in failed and mine is None and links:
            _, channel, key = links[0]
            try:
                remote_wake.open_hello(
                    key, channel.receive(time.monotonic() + _REMOTE_HELLO_S + 1.0)
                )
            except OSError as error:
                mine = f"hello: {_error_name(error)}"
            except (RuntimeError, ValueError):
                mine = "hello: rejected"
        return _merge_failures(self._comm.allgather((mine, led)), wanted)

    def _setup_rdma(self, rank: int, followers: Sequence[int]) -> tuple[object, dict[int, str]]:
        """Connect an RDMA queue pair to each remote follower that can; all ranks call it together.

        Each remote follower draws a MAC key, then opens a receiving channel
        on its fabric card, NIQL's choice for its GPU and NUMA node
        (``remote_wake.topology``): its GPU's card behind a shared PCIe switch,
        else the first fabric card on its socket (InfiniBand, RoCE in a VRF, or
        listed by the job), never a card that carries a default route, reaches
        a file system's server or is LNet's. Its blob, key and card reach
        the leader only through the MPI bootstrap. The leader sends to each
        from its own card on that follower's rail (:func:`_leader_card`).
        Both sides then connect and prove the path (:meth:`_link`).

        Returns:
            ``(state, failed)``: the leader's list of ``(rank, channel, key)``
            in rank order and a remote follower's ``(channel, key)`` (``None``
            on other ranks, and on a follower that failed); ``failed`` maps
            every other follower to its reason, the same on every rank.
            Everything a failed follower opened here is closed again.
        """
        size = len(self._tiers)
        deadline = time.monotonic() + _REMOTE_SETUP_S
        mine: str | None = None  # this follower's own failure
        led: dict[int, str] = {}  # the leader's failures, per follower
        domains: list[remote_wake.RdmaDomain] = []
        links: list[tuple[int, remote_wake.Channel, bytes]] = []
        failed: dict[int, str] = {}
        agreed: set[int] = set()
        try:
            offer = None
            topology = None
            if rank in followers or rank == 0:
                from tensorrt_llm.logger import logger

                topology = self._topology()
                if topology is not None:
                    logger.debug(_card_line(rank, topology))
            if rank in followers:
                # The MAC key is drawn first, in a step of its own: a failed draw fails this
                # follower in the vote below, as a channel that failed to open, with nothing open.
                try:
                    key = remote_wake.new_key()
                except OSError as error:
                    mine = f"key: {_error_name(error)}"
                else:
                    try:
                        domains.append(
                            remote_wake.RdmaDomain(
                                self._address,
                                receiver=True,
                                fabric=True,
                                gpu_pci=self._gpu_pci,
                                devices=self._rdma_devices,
                            )
                        )
                        channel = remote_wake.Channel(domains[0], receive=True)
                    except OSError as error:
                        mine = _setup_failure(error, topology)
                    else:
                        links.append((rank, channel, key))
                        info = channel.info()
                        card = None
                        if topology is not None:
                            # The card is the port the channel opened: a device's ports can sit
                            # on different link layers and VRFs.
                            card = next(
                                (
                                    c
                                    for c in topology.cards
                                    if c.device == info["device"] and c.port == info["port"]
                                ),
                                None,
                            )
                        # A failed read of the blob fails this follower in the vote below, as a
                        # channel that failed to open; the channel closes with the unagreed links.
                        try:
                            offer = (
                                channel.blob(),
                                key,
                                info["device"],
                                info["port"],
                                None if card is None else card.link,
                                None if card is None else card.vrf,
                                info.get("fabric_tier", 0),
                            )
                        except OSError as error:
                            mine = f"blob: {_error_name(error)}"
            offers = self._comm.gather(offer, root=0)
            blobs = None
            peers: dict[int, bytes] = {}
            if rank == 0:
                blobs = [None] * size
                on_card: dict[tuple[str, int], remote_wake.RdmaDomain] = {}
                for follower in followers:
                    if offers[follower] is None:
                        continue  # its own failure arrives in the allgather
                    blob, key, device, port, link, vrf, tier = offers[follower]
                    self._rdma_tiers[follower] = tier
                    self._rdma_cards[follower] = device
                    card = _leader_card(topology, device, link, vrf, port)
                    if card is None:
                        led[follower] = (
                            _NO_LEADER_CARDS
                            if topology is None
                            else _no_rail_card(device, link, vrf)
                        )
                        continue
                    try:
                        if card not in on_card:
                            on_card[card] = _leader_rdma_domain(self._address, card)
                            domains.append(on_card[card])
                        channel = remote_wake.Channel(on_card[card], receive=False)
                    except OSError as error:
                        led[follower] = (
                            f"the leader's {card[0]} port {card[1]}: {_setup_failure(error)}"
                        )
                        continue
                    links.append((follower, channel, key))
                    try:
                        blobs[follower] = channel.blob()
                    except OSError as error:
                        # Its scatter entry stays empty, and the link closes with the unagreed.
                        led[follower] = (
                            f"the leader's blob on {card[0]} port {card[1]}: {_error_name(error)}"
                        )
                        continue
                    peers[follower] = blob
            failed = self._link(rank, followers, links, peers, blobs, mine, led, deadline)
            agreed = {follower for follower in followers if follower not in failed}
        finally:
            _close_unagreed(links, agreed, domains)
        if rank == 0:
            return links, failed
        if links:
            self.remote_info = links[0][1].info()
            return links[0][1:], failed
        return None, failed

    def _setup_tcp(
        self, rank: int, followers: Sequence[int], measuring: Sequence[int] = ()
    ) -> tuple[object, dict[int, str], set[int]]:
        """Connect a TCP channel to remote followers; all ranks call it together.

        ``followers`` need one: RDMA did not serve them. ``measuring`` have
        RDMA: each gets a TCP channel too only where NIQL's verdict for the
        pair says RDMA and TCP are both safe, for the measure
        (:meth:`_measure_pairs`). One that gets none keeps RDMA alone, and
        the leader says why at INFO.

        Each follower offers its socket address (:func:`_follower_address`)
        and its card's descriptor (:func:`_own_endpoint`), or why it has
        none. The leader connects from its own card on that follower's rail
        (:func:`_leader_socket_source`): bound to that card's address where
        only its VRF holds it or the pair pins, else from the source the main
        routing table picks; that source, as the follower's address, must
        keep off NIQL's never paths. Where the main table's route does not,
        but NIQL's verdict pins the pair, the kernel's TCP route through the
        pin's device from the card's address is judged instead, and the pair
        is served only while it stays pinned (:meth:`_link`): the leader dials
        it strict, so a pinned connection that fails at setup fails the pair
        rather than take the refused route. These routes are looked up before
        the follower's listeners have ports, and policy routing can pick a
        route by destination port, so a refused route that the pin does not
        clear is only logged: the port screen, which judges each listener the
        leader would dial by the port it took (:func:`_port_refusal`), decides,
        and it too dials a pair strict where only the plain listener's port is
        refused. It takes NIQL's verdict
        for the pair (:func:`_leader_choice`) and broadcasts whom it connects to, with its
        descriptor for each, so the follower takes the same verdict from the
        same bytes, and the verdict's measure gap, which every rank needs to
        bound the measure alike (:meth:`_measure_pairs`). Both ends then open their TCP
        endpoints (``remote_wake.TcpDomain``), each with the verdict's bind
        device and NIQL's pin flag when the pair pins (an end in a VRF has no
        device: its VRF pins it); NIQL falls back to the plain path if the
        pinned one fails at setup, except for a strict pair. MAC keys and blobs (which carry the
        follower's admission token) reach the other side only through the MPI
        bootstrap, and the leader connects to each follower in rank order
        (:meth:`_link`). Both ends log the pair's pin (:func:`_pin_state`).

        Returns:
            ``(state, failed, connected, gaps)``: ``state`` as
            :meth:`_setup_rdma`'s, for every follower connected (of either
            list); ``failed`` maps each of ``followers`` that failed to its
            reason; ``connected`` holds every follower now connected; ``gaps``
            maps each of them to its pair's measure gap in nanoseconds (0 where
            NIQL's verdict asks for no measure, or there is none). The last
            three are the same on every rank. Everything a follower that failed
            opened here is closed again.
        """
        size = len(self._tiers)
        deadline = time.monotonic() + _REMOTE_SETUP_S
        wanted = sorted({*followers, *measuring})
        mine: str | None = None
        led: dict[int, str] = {}
        own: remote_wake.Endpoint | None = None
        own_note: str | None = None
        offer = None
        if rank in wanted:
            if self._address is None:
                mine = self._address_note or "no peer-reachable address"
            else:
                if self._card is None:
                    own_note = "no card holds its address"
                else:
                    card_device, _, _, card_port = self._card
                    own, own_note = _own_endpoint(
                        self._gpu_pci, card_device, card_port, self._address
                    )
                offer = (self._address, self._card, None if own is None else own.data, own_note)
        offers = self._comm.gather(offer, root=0)
        # The leader: whom it connects to and from where, its verdict for each pair, and its
        # descriptor for each follower (or why there is none).
        dialing = None
        plans: dict[
            int,
            tuple[str | None, tuple[str, int] | None, remote_wake.PairChoice | None, str | None],
        ] = {}
        # Each dialed follower's address, and the plain dial's source and its VRF, for the port
        # screen.
        screens: dict[int, tuple[str, str | None, str | None]] = {}
        # The leader's: each measured follower given no TCP channel, and why.
        unmeasured: dict[int, str] = {}
        if rank == 0:
            dialing = {}
            railed = [f for f in wanted if offers[f] is not None and offers[f][1] is not None]
            topology = self._topology() if railed else None
            described: dict[
                tuple[str, int, str], tuple[remote_wake.Endpoint | None, str | None]
            ] = {}
            # The leader's cards' socket addresses, each looked up once for this setup.
            sockets: dict[tuple[str, int], tuple[str | None, str]] = {}
            for follower in wanted:
                if offers[follower] is None:
                    continue  # its own failure arrives in the allgather
                address, card, data, why = offers[follower]
                local = vrf = source_card = None
                if card is not None:
                    local, vrf, source_card, refusal = _leader_socket_source(
                        topology, *card, sockets=sockets
                    )
                    if refusal is not None:
                        led[follower] = refusal
                        continue
                # Bound to its card's address only where a VRF alone holds it: elsewhere the main
                # table picks the source, which the screen judges, unless the pair pins (below).
                bound = local if vrf else None
                if bound is not None:
                    # Bound inside the VRF, the connection takes the VRF's route, whose device
                    # the screen judges too.
                    refused = remote_wake.refused_egress(
                        address, bound, self._allow_frontend, oif=vrf
                    )
                else:
                    refused = remote_wake.refused_egress(address, None, self._allow_frontend)
                source = choice = None
                note = f"the follower: {why or 'no descriptor'}"
                if data is not None:
                    source, choice, note = _leader_choice(
                        topology, self._gpu_pci, card, data, local, described
                    )
                strict = None
                # The device the leader's socket binds when NIQL's verdict pins the pair.
                device = choice.src_bind if choice is not None and choice.pin == 1 else ""
                if (
                    refused is not None
                    and device
                    and remote_wake.refused_egress(address, local, self._allow_frontend, oif=device)
                    is None
                ):
                    # The main table's route leaves from a never device. A pair that NIQL pins
                    # leaves through its card's device instead, from its card's address: where
                    # the kernel's TCP route through that device from that address is not
                    # refused, the pair may use only its pinned path.
                    strict = refused
                if follower not in followers and (choice is None or not choice.measure):
                    # It keeps RDMA alone, unmeasured: TCP is not as safe for the pair.
                    unmeasured[follower] = note if choice is None else choice.line
                    continue
                if strict is not None:
                    _log_at(
                        f"MPI idle notification TCP route for rank {follower}: the main table's "
                        f"route is a never path ({strict}), the pinned route through {device} is "
                        "not; the pair is served only while it stays pinned",
                        True,
                    )
                elif refused is not None:
                    # These lookups carry no port, since the follower's listeners have none yet,
                    # and policy routing can pick a route by destination port: the port screen
                    # (_port_refusal) decides once they have theirs.
                    _log_at(
                        f"MPI idle notification TCP route for rank {follower}: the route without a "
                        f"port is a never path ({refused}); the leader screens its listeners by "
                        "their ports",
                        True,
                    )
                if choice is not None and choice.pin == 1:
                    bound = local  # a pinned channel binds its card's address and device
                gap = 0 if choice is None else choice.measure_gap_ns
                dialing[follower] = (None if source is None else source.data, note, gap, strict)
                plans[follower] = (bound, source_card, choice, note)
                screens[follower] = (address, local if vrf else None, vrf)
        dialing = self._comm.bcast(dialing, root=0)
        # Each pair's follower card, as this rank knows it: the leader all, a follower its own.
        offers_card = (
            {follower: offers[follower][1] for follower in dialing}
            if rank == 0
            else {rank: self._card}
        )
        domains: list[remote_wake.TcpDomain] = []
        links: list[tuple[int, remote_wake.Channel, bytes]] = []
        failed: dict[int, str] = {}
        agreed: set[int] = set()
        try:
            # The follower's verdict, from the leader's descriptor and its own, then its endpoint.
            choice: remote_wake.PairChoice | None = None
            choice_note = own_note
            ours = None
            if rank in dialing:
                source, note, _, _ = dialing[rank]
                if own is not None and source is None:
                    choice_note = note
                elif own is not None:
                    try:
                        choice = remote_wake.pair_choice(
                            remote_wake.Endpoint.from_bytes(source), own
                        )
                    except (OSError, ValueError) as error:
                        choice_note = f"no verdict ({error})"
                pin = choice.dst_bind if choice is not None and choice.pin == 1 else None
                # The MAC key is drawn first, in a step of its own, as on RDMA (_setup_rdma).
                try:
                    key = remote_wake.new_key()
                except OSError as error:
                    mine = f"key: {_error_name(error)}"
                else:
                    try:
                        # The domain names the card that holds its address (its descriptor's
                        # dev:port), so NIQL binds in that card's VRF; an address with no card
                        # (the front end's) names none.
                        device, port = (
                            (None, None) if self._card is None else (self._card[0], self._card[3])
                        )
                        domains.append(
                            remote_wake.TcpDomain(self._address, device=device, port=port)
                        )
                        # When the pair pins, both ends say so, an end in a VRF with no device.
                        channel = remote_wake.Channel(
                            domains[0], receive=True, bind_device=pin, pinned=pin is not None
                        )
                    except OSError as error:
                        mine = f"listen: {_error_name(error)}"
                    else:
                        links.append((rank, channel, key))
                        # The leader screens its dial by the ports the listeners took.
                        try:
                            ours = (channel.blob(), key, _listener_ports(channel))
                        except OSError as error:
                            mine = f"listen: {_error_name(error)}"
            theirs = self._comm.gather(ours, root=0)
            blobs = None
            peers: dict[int, bytes] = {}
            # The leader's: each pair the port screen leaves only its pinned path, and the plain
            # listener's refusal.
            pinned_by_port: dict[int, str] = {}
            if rank == 0:
                blobs = [None] * size
                # One domain per address and the card that holds it: two cards may hold one address
                # in two VRFs.
                on_address: dict[
                    tuple[str | None, tuple[str, int] | None], remote_wake.TcpDomain
                ] = {}
                for follower in dialing:
                    if theirs[follower] is None:
                        continue  # its own failure arrives in the allgather
                    local, source_card, choice, _ = plans[follower]
                    pin = choice.src_bind if choice is not None and choice.pin == 1 else None
                    strict = dialing[follower][3] is not None
                    refusal, unpinned, plain_refused = _port_refusal(
                        *screens[follower],
                        theirs[follower][2],
                        pin,
                        local,
                        strict,
                        self._allow_frontend,
                    )
                    if refusal is not None:
                        led[follower] = refusal
                        continue
                    if unpinned is not None:
                        _log_at(
                            f"MPI idle notification TCP route for rank {follower}: {unpinned}; "
                            "the leader dials its plain listener alone",
                            True,
                        )
                        # Dial from the source the plain listener's screen judged: a card's
                        # address inside its VRF, or for a card outside a VRF none, so the main
                        # table picks one.
                        pin, local = None, screens[follower][1]
                    if plain_refused is not None:
                        _log_at(
                            f"MPI idle notification TCP route for rank {follower}: the plain "
                            "listener's route is a never path by the port it listens on "
                            f"({plain_refused}), the pinned listener's route through "
                            f"{pin or screens[follower][2]} is not; the pair is served only while "
                            "it stays pinned",
                            True,
                        )
                        strict = True
                        pinned_by_port[follower] = plain_refused
                    try:
                        # A domain bound to the card's address names that card, so NIQL binds in
                        # the card's VRF; the main table's source names none.
                        named = None if local is None else source_card
                        if (local, named) not in on_address:
                            device, port = (None, None) if named is None else named
                            on_address[(local, named)] = remote_wake.TcpDomain(
                                local, device=device, port=port
                            )
                            domains.append(on_address[(local, named)])
                        # A pair that may use only its pinned path never dials the plain one.
                        channel = remote_wake.Channel(
                            on_address[(local, named)],
                            receive=False,
                            bind_device=pin,
                            pinned=pin is not None,
                            strict=strict,
                        )
                    except OSError as error:
                        led[follower] = f"the leader's endpoint: {_error_name(error)}"
                        continue
                    links.append((follower, channel, theirs[follower][1]))
                    try:
                        blobs[follower] = channel.blob()
                    except OSError as error:
                        # Its scatter entry stays empty, and the link closes with the unagreed.
                        led[follower] = f"the leader's blob: {_error_name(error)}"
                        continue
                    peers[follower] = theirs[follower][0]
            pinned_only = {f: plan[3] for f, plan in dialing.items() if plan[3] is not None}
            pinned_only.update(pinned_by_port)
            missed = self._link(
                rank,
                wanted,
                links,
                peers,
                blobs,
                mine,
                led,
                deadline,
                _REMOTE_DIAL_S,
                pinned_only,
                dial_first=True,
            )
            agreed = {follower for follower in dialing if follower not in missed}
            failed = {follower: why for follower, why in missed.items() if follower in followers}
            if rank == 0:
                for follower in measuring:
                    why = unmeasured.get(follower) or missed.get(follower)
                    if why is not None:
                        _log_at(
                            f"MPI idle notification measure for rank {follower}: not measured "
                            f"({why}); it keeps rdma alone",
                            True,
                        )
            for follower, channel, _ in links:
                # A pair whose follower's address no card holds has no pin to speak of.
                if follower not in agreed or offers_card.get(follower) is None:
                    continue
                if rank == 0:
                    _, _, choice, choice_note = plans[follower]
                    where = f"for rank {follower}"
                else:
                    where = f"at rank {rank}"
                info, words = _pin_state(choice, channel.info(), choice_note)
                _log_at(
                    f"MPI idle notification TCP pin {where}: {words}"
                    + ("" if choice is None else f"; {choice.line}"),
                    info,
                )
        finally:
            _close_unagreed(links, agreed, domains)
        gaps = {follower: dialing[follower][2] for follower in agreed}
        if rank == 0:
            return links, failed, agreed, gaps
        return (links[0][1:] if links else None), failed, agreed, gaps

    def _measure_pairs(
        self,
        rank: int,
        measured: Sequence[int],
        rdma: dict[int, tuple[int, remote_wake.Channel, bytes]],
        tcp: dict[int, tuple[int, remote_wake.Channel, bytes]],
        gap_ns: int,
    ) -> dict[int, remote_wake.Measured]:
        """Time each measured follower's RDMA channel against its TCP channel; all ranks call it together.

        The leader times every pair at once (``remote_wake.measure``) while
        each measured follower answers (``remote_wake.measure_answer``), right
        after both channels proved themselves and before either carries
        anything else. Every rank then takes each pair's agreed verdict
        (:func:`_agree_measures`). Each end logs its pair's line: both medians,
        the transport chosen and why, and NIQL's own line. The leader also logs
        what the measure cost the job's setup, at INFO: the pairs, the call's
        time and the probe gap.

        Args:
            measured: The followers with both channels, the same on every rank.
            rdma: This rank's RDMA links by follower (the leader's, or its own).
            tcp: Its TCP links, likewise.
            gap_ns: How far apart the probes go, the same on every rank: the
                largest of the measured pairs' gaps, so that every follower's
                CPUs idle before each probe as deeply as between real wakes.

        Returns:
            Each measured follower's verdict; one without a ``choice`` has none.
        """
        start = time.monotonic()
        deadline = start + _REMOTE_MEASURE_S + remote_wake.MEASURE_STEPS * gap_ns / 1e9
        mine: dict[int, remote_wake.Measured] | remote_wake.Measured | None = None
        try:
            if rank == 0 and measured:
                pairs = [(rdma[follower][1], tcp[follower][1]) for follower in measured]
                mine = dict(zip(measured, remote_wake.measure(pairs, gap_ns, deadline)))
            elif rank in measured:
                mine = remote_wake.measure_answer(rdma[rank][1], tcp[rank][1], deadline)
        except OSError as error:
            # Refused arguments: this rank has no verdict for any of its pairs.
            failure = remote_wake.Measured(None, "failed", -(error.errno or errno.EPROTO), 0, 0, "")
            mine = {follower: failure for follower in measured} if rank == 0 else failure
        if rank == 0:
            pairs_word = "pair" if len(measured) == 1 else "pairs"
            _log_at(
                f"MPI idle notification measure: {len(measured)} {pairs_word} timed in "
                f"{(time.monotonic() - start) * 1e3:.0f} ms, probes {gap_ns / 1e6:g} ms apart",
                True,
            )
        agreed = _agree_measures(self._comm, rank, measured, mine)
        for follower in measured:
            if rank not in (0, follower):
                continue
            info, words = _measure_state(agreed[follower])
            where = f"for rank {follower}" if rank == 0 else f"at rank {rank}"
            line = agreed[follower].line
            _log_at(
                f"MPI idle notification measure {where}: {words}" + (f"; {line}" if line else ""),
                info,
            )
        return agreed

    def _connect_followers(
        self, rank: int, followers: Sequence[int]
    ) -> tuple[dict[int, str], dict[int, list[str]], dict[str, dict[int, _Link]]]:
        """Give each remote follower its channel; all ranks call it together.

        Each follower takes the first of ``self._remote`` that it and the
        leader can set up: RDMA on its fabric card, else TCP. With the measure
        on (as ``prepare_idle_notification`` sets it), an RDMA
        follower whose pair NIQL finds safe on TCP too also gets a TCP
        channel; the two are timed against each other (:meth:`_measure_pairs`), the
        follower keeps the faster, and the other closes. A pair the measure
        gives no verdict closes both, and is set up again on RDMA alone, then
        by the same order.

        Returns:
            ``(uses, reasons, held)``: each follower's transport (none where
            neither served it), why each transport did not serve a follower or
            why the measure chose TCP, and this rank's kept links by transport
            and follower (the leader's for each follower, a follower's own).
            Until they are returned the links are this call's, so a step that
            raises first closes every one of them: a close that fails is
            logged, the others still close, and the step's error goes on.
        """
        uses: dict[int, str] = {}
        reasons: dict[int, list[str]] = {}
        held: dict[str, dict[int, _Link]] = {"rdma": {}, "tcp": {}}
        gaps: dict[int, int] = {}

        def assign(remaining: list[int], measure: bool) -> list[int]:
            # The static order; with measure, TCP for RDMA followers too. Returns the followers
            # that hold both channels, the same on every rank.
            measured: list[int] = []
            for candidate in self._remote:
                measuring = (
                    [f for f in followers if uses.get(f) == "rdma"]
                    if measure and candidate == "tcp"
                    else []
                )
                if not remaining and not measuring:
                    break
                connected: set[int] = set()
                if candidate == "rdma":
                    state, failed = self._setup_rdma(rank, remaining)
                else:
                    state, failed, connected, tcp_gaps = self._setup_tcp(rank, remaining, measuring)
                    gaps.update(tcp_gaps)
                if rank == 0:
                    held[candidate].update((item[0], item) for item in state)
                elif state is not None:
                    held[candidate][rank] = (rank, *state)
                for follower in remaining:
                    if follower in failed:
                        reasons.setdefault(follower, []).append(f"{candidate}: {failed[follower]}")
                    else:
                        uses[follower] = candidate
                remaining = [follower for follower in remaining if follower in failed]
                measured = [follower for follower in measuring if follower in connected]
            return measured

        try:
            measured = assign(list(followers), self._measure and "rdma" in self._remote)
            if not measured:
                return uses, reasons, held
            gap_ns = max(gaps[follower] for follower in measured)
            verdicts = self._measure_pairs(rank, measured, held["rdma"], held["tcp"], gap_ns)
            again = []
            for follower in measured:
                choice = verdicts[follower].choice
                # The loser closes; without a verdict, both do: neither stream's position is known.
                # A close that fails is logged and the rest still close, so every rank goes on
                # together: for a pair without a verdict, to its setup again.
                for transport in ("rdma", "tcp"):
                    if transport != choice:
                        link = held[transport].pop(follower, None)
                        if link is not None:
                            _close_logged(link[1].close, "a link")
                if choice is None:
                    del uses[follower]
                    again.append(follower)
                elif choice == "tcp":
                    uses[follower] = "tcp"
                    reasons.setdefault(follower, []).append(
                        f"measure: tcp {verdicts[follower].why}"
                    )
            if again:
                assign(again, False)
        except BaseException:
            for links in held.values():
                for _, channel, _ in links.values():
                    _close_logged(channel.close, "a link")
            raise
        return uses, reasons, held

    def close_unstarted(self, executor: PyExecutor) -> None:
        """Release this runtime for an ``executor`` whose worker failed to start.

        Only :meth:`worker`'s teardown closes this rank's node wake group, so
        a start that fails after :func:`prepare_idle_notification` closes it
        here: its mapping is released, and rank 0's close also closes the
        group. No collective runs, and the communicator stays retained
        (``_RETAINED_COMMS``). The executor no longer holds this runtime.
        """
        executor._idle_notification_runtime = None
        group, self._node_group = self._node_group, None
        if group is not None:
            _close_node_group(group)  # the start's own error is the one to raise

    @contextmanager
    def worker(self, executor: PyExecutor) -> Iterator[None]:
        import zmq

        from tensorrt_llm.executor.ipc import ZeroMqQueue

        owner = threading.get_ident()
        rank = executor.dist.rank
        node_group = self._node_group
        node_follower = rank != 0 and self._tier(rank) is WakeTier.NODE
        if node_follower and node_group is None:
            raise RuntimeError("A same-node follower has no node wake group")
        queues: list[ZeroMqQueue] = []
        senders: list[ZeroMqQueue] = []
        # The leader's remote followers that ZeroMqQueue serves, in rank order.
        zmq_followers: list[int] = []
        receiver: ZeroMqQueue | None = None
        # A ZeroMqQueue follower's watch on its leader's connection (_LeaderWatch).
        watch: _LeaderWatch | None = None
        # Remote followers' own channels (RDMA queue pairs or TCP connections):
        # the leader's (rank, channel, key) per follower in rank order, or this
        # follower's (channel, key).
        direct: list[_Link] = []
        direct_in: tuple[remote_wake.Channel, bytes] | None = None
        # The leader's wake group over its remote followers and the same-node
        # word, for its notices with send="auto".
        fanout: remote_wake.NoticeFanout | None = None
        notification: IdleRequestNotification | None = None
        last_value = 0
        # Whether a completed loop's ranks meet before any closes: in a group
        # with RDMA or ZeroMqQueue followers, which every rank knows from the
        # agreed setups.
        meet = False
        # No notice has gone to a remote follower yet (send, vote_completed).
        self._noticed = False

        def check_owner() -> None:
            if threading.get_ident() != owner:
                raise RuntimeError("Idle notification socket used from another thread")

        def send(notice: Notice) -> None:
            check_owner()
            # Until an idle vote fences it, a remote follower may wait for this notice.
            self._noticed = self._noticed or bool(direct) or bool(senders)
            # A group's remote followers use their own channels, so with a wake
            # group there are no ZeroMqQueue senders.
            value = 0 if node_group is None else _node_notice(*notice)
            if fanout is not None and node_group is not None:
                node_group.check_value(value)
            try:
                if fanout is not None:
                    fanout.send(remote_wake.notice_record(*notice), value)
                    return
                if direct:
                    record = remote_wake.notice_record(*notice)
                    for _, channel, key in direct:
                        channel.send(remote_wake.seal(key, record))
                for queue in senders:
                    queue.put(notice)
            except Exception as error:
                # A remote follower that this notice did not reach stays parked: its
                # receive has no bound, and the error that ends this loop never reaches
                # it, even once a client has that error. So the executor's rank-crash
                # kill must not stand down then.
                why = _error_name(error) if isinstance(error, OSError) else type(error).__name__
                raise IdleNotificationUndelivered(
                    f"MPI idle notification: could not send a notice to remote followers ({why})"
                ) from error
            if node_group is not None:
                try:
                    node_group.publish(value)
                except Exception as error:
                    if not direct and not senders:
                        raise  # same-node followers alone: closing the group wakes them
                    # This notice already went to remote followers, but a failed loop closes their
                    # channels and queues without confirming it, which can drop it. Such a
                    # follower stays parked, as when the send itself fails.
                    why = _error_name(error) if isinstance(error, OSError) else type(error).__name__
                    raise IdleNotificationUndelivered(
                        "MPI idle notification: could not wake the same-node followers after a "
                        f"notice went to remote followers ({why})"
                    ) from error

        def open_epoch(epoch: int) -> None:
            check_owner()
            if fanout is not None:
                fanout.prepare(
                    [remote_wake.notice_record(epoch, True, count) for count in _PRESEALED_COUNTS]
                )

        def receive() -> Notice:
            nonlocal last_value
            check_owner()
            if node_follower:
                last_value = node_group.wait(last_value)
                return _node_notice_decode(last_value, notification.epoch)
            if direct_in is not None:
                channel, key = direct_in
                return remote_wake.open_notice(key, channel.receive(), notification.epoch)
            if watch is None:
                raise RuntimeError("The leader has no follower notification receiver")
            # The follower's queue is bound, so ZeroMqQueue drops a frame that
            # fails its HMAC check and keeps waiting: a peer without the key
            # cannot end this wait. The end of the leader's connection does,
            # with an error (_LeaderWatch).
            return cast(Notice, watch.receive())

        # An IdleNotificationUndelivered that ends the loop, which no cleanup error replaces.
        undelivered: IdleNotificationUndelivered | None = None
        try:
            # Remote followers' transports (:meth:`_connect_followers`): RDMA on
            # each follower's fabric card, else TCP, unless the measure finds
            # TCP faster. A follower left with neither puts the whole group on
            # ZeroMqQueue, which needs every remote follower's socket address
            # and a leader's path to it that setup does not refuse (a refused
            # path is no failed transport: ZeroMqQueue would take it too);
            # without both for each, the group keeps the existing wait across
            # nodes.
            transport = "zmq"
            inactive = None
            followers = None
            if self._tiers is not None:
                followers = [
                    r for r in range(1, len(self._tiers)) if self._tiers[r] is WakeTier.REMOTE
                ]
            uses, reasons, held = self._connect_followers(rank, followers or [])
            remaining = [follower for follower in followers or () if follower not in uses]
            if followers and not remaining:
                transport = "+".join(
                    sorted(set(uses.values()), key=lambda name: self._remote.index(name))
                )
                meet = "rdma" in uses.values()
                if rank == 0:
                    direct = [held[uses[follower]][follower] for follower in followers]
                elif rank in uses:
                    direct_in = held[uses[rank]][rank][1:]
            else:
                # Every rank closes its links and goes on to the fallback together: a close
                # that fails is logged, and the rest still close.
                for links in held.values():
                    for _, channel, _ in links.values():
                        _close_logged(channel.close, "a link")
                uses = {}
                if followers:
                    # Every rank takes this branch together, since the setups'
                    # outcomes are agreed. ZeroMqQueue would carry every remote
                    # follower's notices, so each needs its socket address.
                    stranded = [r for r in followers if r in self._addressless]
                    # ...and the leader's connection to it would leave as the socket's would.
                    blocked = [
                        r
                        for r in remaining
                        if any(_LEADER_PATH in reason for reason in reasons.get(r, ()))
                    ]
                    if blocked:
                        inactive = (
                            f"remote follower {blocked[0]} has neither RDMA nor a socket "
                            f"({'; '.join(reasons[blocked[0]])})"
                        )
                    elif stranded:
                        why = "; ".join(reasons.get(remaining[0], ()))
                        inactive = (
                            f"remote follower {remaining[0]} has neither RDMA nor a socket ({why})"
                            if stranded[0] == remaining[0]
                            else f"remote follower {remaining[0]} has neither RDMA nor a socket "
                            f"({why}), and follower {stranded[0]} has no socket address for "
                            "ZeroMqQueue"
                        )
                    else:
                        # The leader's ZeroMqQueue dials each remote follower's socket
                        # address by the main table: screen that route by the TCP path's
                        # rules, and agree before any queue opens. Unlike the TCP path's,
                        # this screen refuses without a port: a follower's queue takes a
                        # peer before its HMAC check can run (_zmq_queue_limits), so it
                        # binds one only for a group that can use it. Each queue's port
                        # is screened too before the leader dials it (_queue_port_refusal).
                        addresses = self._comm.gather(
                            self._address if rank in followers else None, root=0
                        )
                        refused = None
                        if rank == 0:
                            for follower in followers:
                                why = remote_wake.refused_egress(
                                    addresses[follower], None, self._allow_frontend
                                )
                                if why is not None:
                                    refused = (
                                        f"remote follower {follower} has no socket path for "
                                        f"ZeroMqQueue ({_LEADER_PATH}: {why})"
                                    )
                                    break
                        inactive = self._comm.bcast(refused, root=0)
            if inactive is None and transport == "zmq":
                # ZeroMqQueue's path is proven before the group commits to it, as the
                # TCP channel's hello proves its own (_link): each remote follower binds
                # its queue, the leader dials each and puts a hello, and each follower
                # must take it within _REMOTE_HELLO_S. A bind, dial or hello that fails
                # anywhere keeps every rank on the existing wait. So does a follower that
                # cannot tell its leader's connection apart at the hello (_LeaderWatch.pin).
                from queue import Empty

                options = _zmq_queue_options()
                zmq_failure = None
                if rank != 0 and not node_follower:
                    try:
                        receiver = ZeroMqQueue(
                            address=(f"tcp://{self._address}:*", None),
                            is_server=True,
                            name="idle-request-notification",
                            socket_options=options,
                        )
                    except zmq.ZMQError as error:
                        zmq_failure = (
                            f"remote follower {rank} cannot bind its ZeroMqQueue ({error})"
                        )
                    except OSError as error:
                        # The queue draws its HMAC key (os.urandom) once it is bound: a failed
                        # draw goes into the vote below, as a failed bind does. A queue whose
                        # construction raised is its own to clean up (ZeroMqQueue.__del__).
                        zmq_failure = (
                            f"remote follower {rank} cannot open its ZeroMqQueue "
                            f"(key: {_error_name(error)})"
                        )
                    else:
                        queues.append(receiver)
                        try:
                            # Before the address goes out, so that the watch sees the
                            # leader's connection arrive.
                            watch = _LeaderWatch(receiver)
                        except zmq.ZMQError as error:
                            zmq_failure = (
                                f"remote follower {rank} cannot watch its ZeroMqQueue's "
                                f"connections ({error})"
                            )
                # Authentication material is exchanged only through the existing
                # MPI bootstrap, never through settings, diagnostics or logs.
                endpoints = self._comm.gather(
                    receiver.address if receiver is not None and watch is not None else None,
                    root=0,
                )
                if rank == 0:
                    for follower, endpoint in enumerate(endpoints[1:], start=1):
                        if endpoint is not None and self._tier(follower) is WakeTier.NODE:
                            raise RuntimeError("Inconsistent idle notification wake tiers")
                        if endpoint is None:
                            # Same-node, or its queue or watch failed, which it reports.
                            continue
                        why = _queue_port_refusal(endpoint[0], self._allow_frontend)
                        if why is not None:
                            # Into the vote below, before the leader opens a queue to it.
                            zmq_failure = zmq_failure or (
                                f"remote follower {follower} has no socket path for "
                                f"ZeroMqQueue ({why})"
                            )
                            continue
                        try:
                            queue = ZeroMqQueue(
                                address=endpoint,
                                is_server=False,
                                name="idle-request-notification",
                                socket_options=options,
                            )
                        except zmq.ZMQError as error:
                            # Into the vote below, where the followers already wait.
                            zmq_failure = zmq_failure or (
                                f"the leader cannot open a queue to remote follower {follower} "
                                f"({error})"
                            )
                            continue
                        queues.append(queue)
                        senders.append(queue)
                        zmq_followers.append(follower)
                        try:
                            queue.put(_ZMQ_HELLO)
                        except zmq.ZMQError as error:
                            zmq_failure = zmq_failure or (
                                f"the leader cannot dial remote follower {follower} ({error})"
                            )
                elif receiver is not None and watch is not None:
                    try:
                        # Raises queue.Empty at the bound also while frames that
                        # fail the HMAC check, which the queue drops, keep coming.
                        hello = receiver.get(timeout=_REMOTE_HELLO_S)
                    except Empty:
                        hello = None
                    if hello != _ZMQ_HELLO:
                        zmq_failure = (
                            f"remote follower {rank} got no ZeroMqQueue hello within "
                            f"{_REMOTE_HELLO_S:g} s"
                            + ("" if hello is None else f" ({hello!r} came instead)")
                        )
                    else:
                        why = watch.pin()
                        if why is not None:
                            zmq_failure = (
                                f"remote follower {rank} cannot tell its leader's ZeroMqQueue "
                                f"connection apart ({why})"
                            )
                if followers is None or followers:
                    inactive = next((why for why in self._comm.allgather(zmq_failure) if why), None)
                    # ZeroMqQueue confirms no delivery: a completed loop's ranks meet before
                    # any closes, and only the meeting shows a follower had its last notice.
                    meet = inactive is None
            if inactive is not None:
                from tensorrt_llm.logger import logger

                # Every rank logs it and leaves the executor on the existing
                # wait: no notification is installed, and the executor no
                # longer holds this runtime.
                logger.info(
                    f"MPI idle notification inactive (auto): {inactive}; keeping existing wait"
                )
                self.remote_transport = None
                executor._idle_notification_runtime = None
                # A queue this setup opened closes now, without sending what is queued.
                # Every rank has agreed on the existing wait, so a close that fails is
                # only logged: the others still close, and this rank's loop starts. The
                # watch closes first: the queue's close waits for its monitor socket.
                if watch is not None:
                    try:
                        watch.close()
                    except zmq.ZMQError as error:
                        logger.warning(f"MPI idle notification: a queue's watch ({error})")
                    watch = None
                for queue in queues:
                    try:
                        if queue.socket is not None:
                            queue.socket.setsockopt(zmq.LINGER, 0)
                    except zmq.ZMQError as error:
                        logger.warning(f"MPI idle notification: a queue's linger ({error})")
                    try:
                        queue.close()
                    except zmq.ZMQError as error:
                        logger.warning(f"MPI idle notification: a queue's close ({error})")
                queues.clear()
                senders.clear()
                yield
                return
            self.remote_transport = (
                uses.get(rank, transport) if followers is None or followers else None
            )
            if rank == 0 and followers:
                from tensorrt_llm.logger import logger

                self.remote_fallbacks = {
                    follower: "; ".join(reasons[follower])
                    for follower in followers
                    if uses.get(follower) != "rdma" and follower in reasons
                }
                logger.info(
                    _remote_followers_line(
                        followers,
                        self._remote,
                        uses,
                        reasons,
                        self._rdma_cards,
                        self._rdma_tiers,
                        {
                            follower: held["rdma"][follower][1].info()["device"]
                            for follower in followers
                            if uses.get(follower) == "rdma"
                        },
                    )
                )
                if direct and self._send == "auto":
                    try:
                        fanout = remote_wake.NoticeFanout(
                            remote_wake.group_library(),
                            direct,
                            None if node_group is None else node_group.wake_word(),
                        )
                    except OSError as error:
                        logger.info(
                            "MPI idle notification leader's send: loop (wake group unavailable: "
                            f"{error})"
                        )
                    else:
                        logger.info(
                            "MPI idle notification leader's send: auto (notices sealed ahead, "
                            f"one wake group call for {len(direct)} remote followers"
                            f"{' and the same-node word' if node_group is not None else ''})"
                        )
            # One limit for every follower's tier, so the leader's choice of
            # carrying the count is the same in every notice.
            notification = IdleRequestNotification(
                send,
                receive,
                NODE_NOTICE_MAX_COUNT,
                open_epoch=open_epoch if fanout is not None else None,
            )
            executor.request_broadcaster.idle_notification = notification
            yield
        except IdleNotificationUndelivered as error:
            undelivered = error
            raise
        finally:
            executor.request_broadcaster.idle_notification = None
            # The group points at the channels and the same-node word, which
            # close below; no group call runs after this.
            if fanout is not None:
                fanout.close()
            # An MPI broadcast does not hold its root until the followers have
            # received, so the leader can reach this teardown while its last
            # notice, which can carry the shutdown request, is still queued.
            # A completed loop therefore closes each queue with ZeroMqQueue's
            # bounded linger, which sends what is queued before the context
            # ends. A genuinely failed loop drops queued notices at once and
            # must not wait in collective cleanup before launcher containment.
            # No path frees the group's communicator (_RETAINED_COMMS).
            # Closing rank 0's node wake group
            # keeps its last notice: a same-node follower that has not read it
            # yet still gets it, and a follower with nothing left to read gets
            # an error instead of waiting forever.
            completed = executor._event_loop_completed
            cleanup_error: zmq.ZMQError | OSError | RuntimeError | None = None
            met = True
            # The remote followers whose last notices the leader could not confirm.
            unconfirmed: list[int] = []
            check_owner()
            # A completed loop first waits, within a bound, until the
            # notices it sent have reached each remote follower: closing an
            # RDMA queue pair drops sends the NIC has not finished. A TCP
            # channel's flush only finishes a frame the kernel took in part,
            # since its close still delivers what was written. A failed
            # loop closes at once. A loop whose last notice a later idle vote
            # fenced (vote_completed), or that sent none, has none to wait
            # for, since each follower took them all before it entered that
            # vote. Its flush could only fail where a follower has already
            # closed (NIQL's flush marker), with nothing lost.
            if completed and direct and self._noticed:
                until = time.monotonic() + _REMOTE_FLUSH_S
                unconfirmed = [
                    follower for follower, channel, _ in direct if not channel.flush(until)
                ]
            # A follower that destroys its queue pair while the leader's
            # flush is still under way fails that flush, so no rank of a
            # completed loop closes until every rank is here: the leader
            # once its flush has returned. The wait is bounded: if a
            # rank's loop failed, the others close once the bound passes,
            # as a failed loop does.
            if completed and meet:
                try:
                    unmet = _meet(self._comm, time.monotonic() + _REMOTE_MEET_S)
                except RuntimeError as error:
                    met = False
                    cleanup_error = error
                else:
                    if unmet is not None:
                        from tensorrt_llm.logger import logger

                        met = False
                        _UNMET_MEETINGS.append(unmet)
                        logger.warning(
                            "MPI idle notification: not every rank reached teardown within "
                            f"{_REMOTE_MEET_S:g} s; closing without waiting further"
                        )
            # A flush that timed out cancels nothing, so a last notice can
            # still land during the meeting: before an unmet meeting
            # escalates, look once more, without waiting.
            if unconfirmed and not met:
                links = {follower: channel for follower, channel, _ in direct}
                unconfirmed = [
                    follower
                    for follower in unconfirmed
                    if not links[follower].flush(time.monotonic())
                ]
            # A queue's close sends what is queued only within its bounded linger, and
            # ZeroMqQueue reports no delivery: without the meeting, no follower of a
            # completed loop's queues is confirmed once a notice went out on them after
            # the last idle vote (vote_completed). A loop whose last notice a later vote
            # fenced, or that sent none, left no follower waiting for one: its shutdown
            # came in an ordinary count.
            if completed and not met and self._noticed:
                unconfirmed += zmq_followers
            for channel in [entry[1] for entry in direct] + (
                [direct_in[0]] if direct_in is not None else []
            ):
                try:
                    channel.close()
                except OSError as error:
                    if cleanup_error is None:
                        cleanup_error = error
            # A follower's watch closes before its queue, whose close waits for the
            # monitor socket (_LeaderWatch.close).
            if watch is not None:
                try:
                    watch.close()
                except zmq.ZMQError as error:
                    if cleanup_error is None:
                        cleanup_error = error
            for queue in queues:
                if not completed:
                    try:
                        if queue.socket is not None:
                            queue.socket.setsockopt(zmq.LINGER, 0)
                    except zmq.ZMQError as error:
                        if cleanup_error is None:
                            cleanup_error = error
                try:
                    queue.close()
                except zmq.ZMQError as error:
                    if cleanup_error is None:
                        cleanup_error = error
            if node_group is not None:
                try:
                    node_group.close()
                except OSError as error:
                    if cleanup_error is None:
                        cleanup_error = error
            # If not every rank reached teardown, a follower whose last notices
            # the leader could not confirm may still be waiting for them, and
            # nothing ends an RDMA or ZeroMqQueue follower's wait. Fail as a
            # crashed loop does, so that the executor's rank-crash kill ends the
            # world.
            if unconfirmed and not met:
                raise IdleNotificationUndelivered(
                    "MPI idle notification: could not confirm the last notices to remote "
                    f"followers {unconfirmed}, and not every rank reached teardown"
                ) from cleanup_error
            if cleanup_error is not None:
                if undelivered is None:
                    raise cleanup_error
                # Raising it would replace that error, and the kill would stand down once a
                # client had it. A remote follower may still wait for the notice.
                from tensorrt_llm.logger import logger

                logger.warning(
                    f"MPI idle notification: a teardown close failed ({cleanup_error}); "
                    "keeping the undelivered notice's error"
                )


def prepare_idle_notification(executor: PyExecutor) -> IdleNotificationRuntime | None:
    """Automatically select notification when every rank meets its prerequisites.

    An explicit opt-out or unavailable capability keeps the existing wait.
    Followers on rank 0's node wake through shared memory unless the group
    selects sockets. Each remote follower waits on RDMA on its fabric card
    (``remote_wake.topology``: never a storage, front-end or management card),
    else on its own TCP channel, unless a rank's ``TLLM_MPI_IDLE_NOTIFICATION_REMOTE``
    narrows the group's choice; where both serve a follower safely, a measure
    at setup picks the faster. A remote follower's socket address comes from
    the same card verdict (:func:`_follower_address`): its card's IPv4
    address, or its entry in the optional address map when a card admitted
    for its GPU holds it; the setup proves each path before it is used. Only
    a follower without RDMA needs one: a follower whose GPU has a fabric card
    keeps notification without a usable address. Without a card, a follower
    has no socket address unless ``TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP=1``
    allows the front end, and a socket address is never on a front-end,
    management or storage path otherwise. When the group cannot keep
    notification, every rank logs why.
    """
    from ..distributed import MPIDist

    selected = os.environ.get("TLLM_MPI_IDLE_NOTIFICATION", "auto")
    remote = os.environ.get("TLLM_MPI_IDLE_NOTIFICATION_REMOTE", "auto")
    wake = tuple(os.environ.get(name, default) for name, default in _WAKE_SWITCHES)
    if not isinstance(executor.dist, MPIDist):
        _check_switch("TLLM_MPI_IDLE_NOTIFICATION", [selected])
        _check_switch("TLLM_MPI_IDLE_NOTIFICATION_REMOTE", [remote])
        for (name, _), value in zip(_WAKE_SWITCHES, wake):
            _check_switch(name, [value])
        return None
    from tensorrt_llm._utils import mpi_comm
    from tensorrt_llm.logger import logger

    comm = mpi_comm()
    selections = comm.allgather(selected)
    _check_switch("TLLM_MPI_IDLE_NOTIFICATION", selections, " on every rank")
    # A local opt-out applies to the entire group. "1" is a compatibility
    # alias for auto, never an instruction to bypass missing prerequisites.
    if "0" in selections:
        return None
    remotes = comm.allgather(remote)
    _check_switch("TLLM_MPI_IDLE_NOTIFICATION_REMOTE", remotes, " on every rank")
    # Every rank checks every value, then takes the leader's. The same
    # allgather carries each rank's host name: with the front-end opt-in, a
    # remote follower without a card routes to the leader's host.
    wakes = comm.allgather(wake + (socket.gethostname().split(".")[0],))
    for index, (name, _) in enumerate(_WAKE_SWITCHES):
        _check_switch(name, [values[index] for values in wakes], " on every rank")
    (frontend,) = wakes[0][: len(_WAKE_SWITCHES)]
    allow_frontend = frontend == "1"
    leader_host = wakes[0][len(_WAKE_SWITCHES)] if len(wakes[0]) > len(_WAKE_SWITCHES) else None
    from mpi4py import MPI

    failure = None
    address = None
    try:
        _validate_progress_modes(executor)
    except (AttributeError, TypeError, ValueError) as error:
        failure = f"unsupported or incomplete executor progress contract ({error})"
    if failure is None:
        if (
            comm.Get_size() != executor.dist.world_size
            or comm.Get_rank() != executor.dist.rank
            or MPI.Query_thread() < MPI.THREAD_MULTIPLE
        ):
            failure = "MPI rank/world or thread capability unavailable"
    # The tiers are the communicator's, one per its rank: each rank takes its own by its place in
    # it, which is the executor's rank unless the check above found otherwise.
    member = comm.Get_rank()
    try:
        tiers, node_group = _select_wake_tiers(comm, member, eligible=failure is None)
    except _NodeSplitUnavailable as error:
        # A runtime without the split refuses it on every rank. MPI in error may
        # refuse it on some ranks only: the others then still wait in the split,
        # or have completed it and gone on to their next collective on comm,
        # which a refused rank's barrier does not match, and none of them reaches
        # the vote below. So the refused ranks first meet, for at most
        # _SPLIT_MEET_S. Where every rank refused, all arrive: every follower
        # counts as remote, and the reason fails this rank in the vote, so every
        # rank keeps the existing wait. Otherwise this rank raises the refusal
        # after the bound, as it did at once before setup caught it.
        unmet = _meet(comm, time.monotonic() + _SPLIT_MEET_S)
        if unmet is not None:
            _UNMET_MEETINGS.append(unmet)
            logger.error(
                f"MPI idle notification: MPI refused the split by node on rank "
                f"{executor.dist.rank}, but not every rank arrived within {_SPLIT_MEET_S:g} s; "
                "raising the refusal"
            )
            raise
        tiers, node_group = [WakeTier.REMOTE] * comm.Get_size(), None
        failure = failure or str(error)
    socket_follower = member != 0 and tiers[member] is WakeTier.REMOTE
    rdma_devices = None
    if failure is None:
        try:
            rdma_devices = _rdma_devices()
        except ValueError as error:
            failure = str(error)
    candidates = _remote_candidates(remotes)
    gpu_pci = None
    if socket_follower or (executor.dist.rank == 0 and candidates):
        gpu_pci = remote_wake.gpu_pci_address(getattr(executor, "device_id", None))
    address_note = None
    card = None
    no_zmq = False
    if failure is None and socket_follower:
        found = _follower_address(
            executor.dist.rank, leader_host, gpu_pci, rdma_devices, allow_frontend
        )
        address, address_note = found.address, found.note
        if found.card is not None:
            card = (found.card.device, found.card.link, found.card.vrf, found.card.port)
        if address is None:
            # Only a follower without RDMA needs a socket address.
            if "rdma" in candidates and found.choice is not None:
                logger.info(
                    f"MPI idle notification: rank {executor.dist.rank} has no socket address "
                    f"({address_note}); it needs RDMA on its fabric card"
                )
                no_zmq = True
            else:
                failure = address_note
        # ZeroMqQueue binds and connects by the main table, never inside a VRF.
        no_zmq = no_zmq or found.vrf is not None
    if failure is None and executor.dist.rank == 0 and candidates:
        # The leader's own map entry, if any, is the GID its RoCE cards prefer.
        # It is never required: the leader connects to each TCP follower
        # from its own card on that follower's rail.
        try:
            address = str(_address_map_entry())
        except (KeyError, TypeError, ValueError):
            address = None
    # Each rank's setup failure (None if none), and whether it is a follower
    # without a socket address that ZeroMqQueue can use (it keeps notification
    # on RDMA alone, or only a VRF holds its address): not a failure, but every
    # rank then knows that ZeroMqQueue cannot carry it.
    outcomes = comm.allgather((failure, failure is None and no_zmq))
    failed = [f"rank {r}: {value}" for r, (value, _) in enumerate(outcomes) if value is not None]
    if failed:
        if node_group is not None:
            _close_node_group(node_group)  # every rank keeps the existing wait
        # Every rank logs why the group keeps the existing wait.
        logger.info(f"MPI idle notification inactive (auto): {failed[0]}; keeping existing wait")
        return None
    if executor.dist.rank == 0:
        same_node = tiers.count(WakeTier.NODE)
        logger.info(
            f"MPI idle notification active (auto): {same_node} same-node followers wake "
            f"through shared memory, {len(tiers) - 1 - same_node} remote followers through "
            "their own channels"
        )
        if node_group is not None:
            logger.info(f"MPI idle notification same-node wake: {node_group.impl}")
    return IdleNotificationRuntime(
        comm.Dup(),
        address,
        tiers,
        node_group,
        remote=candidates,
        gpu_pci=gpu_pci,
        rdma_devices=rdma_devices,
        address_note=address_note,
        addressless=(r for r, (_, no_socket) in enumerate(outcomes) if no_socket),
        allow_frontend=allow_frontend,
        card=card,
        measure=True,
    )

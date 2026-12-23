# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host run-ahead of the pipeline-parallel stages (opt-in, ``TLLM_PP_ASYNC_DEPTH``).

What bounds a stage's host today. ``PyExecutor._executor_loop_pp`` launches
micro-batch ``j`` and then synchronizes the sampler event of micro-batch ``j - 1``
on every rank that queued ``j``. The host of a stage can therefore enqueue at most
one forward beyond the one its device runs: whenever the host work of one
iteration (scheduling, resource preparation, host-issued KV page copies, the
launch itself) takes longer than the device time of the forward already queued,
the device idles until the host issues the next forward. On a context server the
per-iteration host work varies a lot (page resumes, admission, reservation
bookkeeping) while the device period is nearly constant, so the device waits on
the host in the slow iterations even when the host is idle in the others.

What ``TLLM_PP_ASYNC_DEPTH=N`` changes. A stage keeps up to
``N`` launched micro-batches unsynchronized and synchronizes the one launched
``N`` iterations earlier instead of the previous one, so its host can enqueue up
to ``N`` forwards beyond the one the device runs and bank the slack of fast
iterations against slow ones. The device side is unchanged: the stage-boundary
transport (``PPCommNCCL`` or the buffered ring of ``pp_buffered.py``) still orders
every forward after its input, so the depth only moves the host, never the data
dependencies. ``N = 1`` (or unset) is the stock loop.

The last stage. It originates the sample-state relay. Stock, it relays the
micro-batch it ran in the previous iteration, which it has just synchronized.
With ``N > 1`` it relays (and synchronizes right before) the micro-batch launched
``N`` iterations earlier instead (``pp_ring.executed_microbatch_offset``); the
other stages still receive every micro-batch at the iteration they always did
(``lag - 1`` after its launch), so the relay messages and their order are
unchanged, only the last stage's send moves ``N - 1`` iterations later.

Why the depth is bounded by the relay lag. A non-last stage relays and handles
the micro-batch launched ``lag - 1`` iterations earlier (``pp_ring.py``); with
``N <= lag - 2`` that micro-batch is always older than the one the stage
synchronized, so every handled micro-batch has finished on this stage's device,
as in the stock loop, and the last stage sends every relay message at least one
iteration before the first stage posts its receive (the pre-forward drain of
``PyExecutor._drain_relay_sends_before_forward`` waits on that send). The first
rank also waits in the relay for the sample state from the last stage, which runs
``pp_size - 1`` periods behind it, so a depth above ``lag - pp_size`` turns device
waits into relay waits; the ring is deepened with ``TLLM_PP_RING_DEPTH``.

Not covered: the asynchronous relay thread (``TLLM_PP_ASYNC_BROADCAST_SAMPLE_STATE=1``)
keeps the stock synchronization; the knob is ignored there with a warning.

This module imports nothing from the package.
"""

import os
from collections import deque
from typing import Any, Deque, List, Mapping, Optional

PP_ASYNC_DEPTH_ENV = "TLLM_PP_ASYNC_DEPTH"


def requested_pp_async_depth(environ: Optional[Mapping[str, str]] = None) -> Optional[int]:
    """The depth ``TLLM_PP_ASYNC_DEPTH`` asks for, or None when it is unset or empty.

    Args:
        environ: environment to read (default ``os.environ``).

    Raises:
        ValueError: the value is not a positive integer.
    """
    environ = os.environ if environ is None else environ
    raw = environ.get(PP_ASYNC_DEPTH_ENV, "").strip()
    if not raw:
        return None
    try:
        depth = int(raw)
    except ValueError:
        raise ValueError(f"{PP_ASYNC_DEPTH_ENV}={raw!r} is not an integer") from None
    if depth < 1:
        raise ValueError(f"{PP_ASYNC_DEPTH_ENV}={depth} must be a positive integer")
    return depth


def resolve_pp_async_depth(
    pp_size: int,
    async_relay: bool,
    lag: int,
    environ: Optional[Mapping[str, str]] = None,
    warn=None,
) -> int:
    """Host run-ahead depth of the non-last stages of a PP executor.

    Args:
        pp_size: pipeline-parallel size of the executor.
        async_relay: whether the sample-state relay runs on its background thread.
        lag: the relay lag of the ring (``pp_ring.relay_lag``).
        environ: environment to read ``TLLM_PP_ASYNC_DEPTH`` from (default ``os.environ``).
        warn: callable taking a message, for a knob that is ignored (default: none).

    Returns:
        1 (the stock loop) when the knob is unset, on a non-PP executor and with the
        asynchronous relay; the requested depth otherwise.

    Raises:
        ValueError: the requested depth is larger than ``lag - 2``.
    """
    depth = requested_pp_async_depth(environ)
    if depth is None or depth == 1 or pp_size <= 1:
        return 1
    if async_relay:
        if warn is not None:
            warn(
                f"{PP_ASYNC_DEPTH_ENV}={depth} is ignored: the asynchronous sample-state "
                "relay keeps the stock one-behind synchronization."
            )
        return 1
    if depth > lag - 2:
        raise ValueError(
            f"{PP_ASYNC_DEPTH_ENV}={depth} exceeds the relay lag minus two ({lag - 2}); "
            "deepen the micro-batch ring with TLLM_PP_RING_DEPTH."
        )
    return depth


class PPHostLookahead:
    """Launched micro-batches of a non-last stage that its host has not synchronized yet.

    ``launched`` records a micro-batch at its launch and returns, oldest first, those
    that the host must synchronize now so that at most ``depth`` stay unsynchronized.
    """

    def __init__(self, depth: int):
        if depth < 2:
            raise ValueError(f"host run-ahead depth {depth} must be at least 2")
        self.depth = depth
        self._pending: Deque[Any] = deque()
        self.max_pending = 0

    def launched(self, batch: Any) -> List[Any]:
        """Record ``batch`` and return the batches to synchronize now, oldest first."""
        self._pending.append(batch)
        self.max_pending = max(self.max_pending, len(self._pending))
        due = []
        while len(self._pending) > self.depth:
            due.append(self._pending.popleft())
        return due

    def __len__(self) -> int:
        return len(self._pending)


def create_pp_host_lookahead(
    pp_size: int,
    is_last_pp_rank: bool,
    async_relay: bool,
    lag: int,
    environ: Optional[Mapping[str, str]] = None,
    warn=None,
) -> Optional[PPHostLookahead]:
    """The host run-ahead tracker of a non-last stage, or None for the stock synchronization.

    None on the last stage (which relays the micro-batch ``N`` iterations back
    instead, ``pp_ring.executed_microbatch_offset``), and wherever
    ``resolve_pp_async_depth`` resolves to 1.
    """
    depth = resolve_pp_async_depth(pp_size, async_relay, lag, environ, warn)
    if depth == 1 or is_last_pp_rank:
        return None
    return PPHostLookahead(depth)


# ---------------------------------------------------------------------------
# Opt-in: host run-ahead of the follower stages only.
#
# Under the stage agreement (``pp_stage_agree.py``) a follower answers a reuse
# proposal when its host adopts the schedule message that carries it, and its
# host trails the first rank by about as many iterations as its device's
# micro-batch backlog, because the one-behind synchronization ties the host to
# the device. ``TLLM_PP_FOLLOWER_ASYNC_DEPTH=N`` gives every non-first stage a
# host run-ahead of ``N`` (2 <= N <= lag - 2; larger values are clamped to
# ``lag - 2``, see the bound above) and leaves the first rank as
# ``TLLM_PP_ASYNC_DEPTH`` sets it. Host scheduling only, as for the run-ahead
# above: forwards, their inputs and their order are unchanged. Unset (or 1):
# every stage as without it.
PP_FOLLOWER_ASYNC_DEPTH_ENV = "TLLM_PP_FOLLOWER_ASYNC_DEPTH"


def requested_follower_async_depth() -> Optional[int]:
    """``TLLM_PP_FOLLOWER_ASYNC_DEPTH`` as an int, or None when unset / empty."""
    raw = os.environ.get(PP_FOLLOWER_ASYNC_DEPTH_ENV, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{PP_FOLLOWER_ASYNC_DEPTH_ENV}={raw!r} is not an integer") from None
    if value < 1:
        raise ValueError(f"{PP_FOLLOWER_ASYNC_DEPTH_ENV}={value} must be at least 1")
    return value


def resolve_follower_async_depth(pp_size: int, async_relay: bool, lag: int) -> Optional[int]:
    """Host run-ahead depth of a follower stage under ``TLLM_PP_FOLLOWER_ASYNC_DEPTH``.

    None when the knob is unset (the stock resolution applies); 1 when it asks for 1,
    on a non-PP executor, with the asynchronous relay, or when the ring is too shallow
    (``lag < 4``); else ``min(N, lag - 2)``.
    """
    value = requested_follower_async_depth()
    if value is None:
        return None
    if value <= 1 or pp_size <= 1 or async_relay or lag - 2 < 2:
        return 1
    return min(value, lag - 2)

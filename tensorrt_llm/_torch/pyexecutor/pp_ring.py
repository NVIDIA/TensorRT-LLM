# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Depth of the pipeline-parallel micro-batch ring and the sample-state relay lag.

``PyExecutor._executor_loop_pp`` keeps ``num_micro_batches`` micro-batches in a
ring. With the synchronous (inline) sample-state relay the first rank, at
iteration ``t``, receives the sample state of the micro-batch it launched at
iteration ``t + 1 - lag`` from the last rank before it schedules ``t + 1``, so at
most ``lag`` micro-batches are in flight: the ring is a closed loop of ``lag``
jobs over ``pp_size`` stages. The default ``lag`` is ``pp_size``, one job per
stage, which runs the pipeline at the pace of the slowest micro-batch in flight
whenever micro-batch costs vary.

``TLLM_PP_RING_DEPTH=N`` (``N >= pp_size``) deepens the ring to ``N`` slots and
keeps the synchronous relay: every non-last rank relays the micro-batch launched
``N - 1`` iterations earlier instead of ``pp_size - 1``, so the first rank can run
up to ``N - 1`` micro-batches ahead of the last stage. Unset (or equal to
``pp_size``), the ring and every offset are the default ones. The asynchronous
relay (``TLLM_PP_ASYNC_BROADCAST_SAMPLE_STATE=1``) keeps its own window and
ignores the knob.

Capacity is not scaled with the ring: the capacity scheduler, the sequence-slot
pool and the KV cache manager still admit ``max_batch_size * pp_size`` requests.
A deeper ring spreads them over more micro-batches; it pays when a micro-batch
holds few requests (long context chunks), not when every micro-batch is full.
"""

import os
from typing import Mapping, Optional

from tensorrt_llm.logger import logger

PP_RING_DEPTH_ENV = "TLLM_PP_RING_DEPTH"


def requested_pp_ring_depth(environ: Optional[Mapping[str, str]] = None) -> Optional[int]:
    """The ring depth ``TLLM_PP_RING_DEPTH`` asks for, or None when it is unset or empty.

    Args:
        environ: environment to read (default ``os.environ``).

    Raises:
        ValueError: the value is not a positive integer.
    """
    environ = os.environ if environ is None else environ
    raw = environ.get(PP_RING_DEPTH_ENV, "").strip()
    if not raw:
        return None
    try:
        depth = int(raw)
    except ValueError:
        raise ValueError(f"{PP_RING_DEPTH_ENV}={raw!r} is not an integer") from None
    if depth < 1:
        raise ValueError(f"{PP_RING_DEPTH_ENV}={depth} must be a positive integer")
    return depth


def resolve_num_micro_batches(
    pp_size: int,
    async_relay: bool,
    min_async_micro_batches: int,
    environ: Optional[Mapping[str, str]] = None,
) -> int:
    """Number of micro-batch slots of the PP ring.

    Args:
        pp_size: pipeline-parallel size of the executor.
        async_relay: whether the sample-state relay runs on its background thread.
        min_async_micro_batches: the slot count the asynchronous relay needs.
        environ: environment to read ``TLLM_PP_RING_DEPTH`` from (default ``os.environ``).

    Returns:
        ``max(pp_size, min_async_micro_batches)`` with the asynchronous relay; the
        requested depth with the synchronous relay when ``TLLM_PP_RING_DEPTH`` is set
        and ``pp_size > 1``; ``pp_size`` otherwise (the default ring).

    Raises:
        ValueError: ``TLLM_PP_RING_DEPTH`` is set below ``pp_size`` on a PP executor.
    """
    if async_relay:
        if pp_size > 1 and requested_pp_ring_depth(environ) is not None:
            logger.warning(
                f"{PP_RING_DEPTH_ENV} is ignored: the asynchronous sample-state relay "
                f"keeps its own window of {max(pp_size, min_async_micro_batches)} "
                "micro-batches."
            )
        return max(pp_size, min_async_micro_batches)
    if pp_size <= 1:
        return pp_size
    depth = requested_pp_ring_depth(environ)
    if depth is None or depth == pp_size:
        return pp_size
    if depth < pp_size:
        raise ValueError(
            f"{PP_RING_DEPTH_ENV}={depth} is smaller than pipeline_parallel_size={pp_size}; "
            "the PP ring needs at least one micro-batch slot per stage."
        )
    logger.info(
        f"PP micro-batch ring of {depth} slots over {pp_size} stages "
        f"({PP_RING_DEPTH_ENV}); sample states are relayed synchronously."
    )
    return depth


def relay_lag(pp_size: int, num_micro_batches: int, async_relay: bool) -> int:
    """Iterations from launching a micro-batch to relaying its sample state on the first rank.

    The asynchronous relay keeps the stock lag of ``pp_size`` (its large slot count
    only absorbs the relay thread's delivery delay); the synchronous relay lags by
    the ring depth, which is ``pp_size`` unless ``TLLM_PP_RING_DEPTH`` deepened it.

    Args:
        pp_size: pipeline-parallel size.
        num_micro_batches: slot count of the ring.
        async_relay: whether the relay runs on its background thread.
    """
    return pp_size if async_relay else num_micro_batches


def executed_microbatch_offset(is_last_pp_rank: bool, lag: int, last_rank_depth: int = 1) -> int:
    """Offset from the current slot to the slot whose sample state this rank relays now.

    The relay chain runs ``(pp_size - 1) -> 0 -> 1 -> ... -> (pp_size - 2)``: the
    last rank relays the micro-batch it ran in the previous iteration (the one
    launched ``last_rank_depth`` iterations earlier with ``TLLM_PP_ASYNC_DEPTH``,
    ``pp_async_depth.py``), every other rank the micro-batch launched ``lag - 1``
    iterations earlier.

    Args:
        is_last_pp_rank: whether this rank is the last pipeline stage.
        lag: the relay lag (``relay_lag``).
        last_rank_depth: host run-ahead depth of the last stage (1: the stock loop).
    """
    return -last_rank_depth if is_last_pp_rank else 1 - lag


def last_rank_due_relay_slot(microbatch_id: int, lag: int, num_micro_batches: int) -> int:
    """Slot of the last rank's relay send whose matching receive the first rank posts now.

    The first rank receives the sample state of micro-batch ``m`` at iteration
    ``m + lag - 1``; the last rank sent it at iteration ``m + 1``. At iteration ``t``
    (slot ``microbatch_id``) the due send is that of micro-batch ``t + 1 - lag``.

    Args:
        microbatch_id: the current slot.
        lag: the relay lag (``relay_lag``).
        num_micro_batches: slot count of the ring.
    """
    return (microbatch_id + 1 - lag) % num_micro_batches

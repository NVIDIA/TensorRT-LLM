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
"""Bounded retry of transient KV transfer-agent failures (sender side, no physical ownership).

A KV write can fail at post time without any fault in the peer: UCX cuda_ipc maps a peer buffer
lazily on first use, and ``cuMemSetAccess`` returns "out of memory" when the local GPU has no free
memory for the mapping (``NIXL_ERR_BACKEND``). One such failure used to fail the whole request.

The retry re-posts the same request, which rewrites the same source bytes to the same destination
pages, so it is exact. Every retry is gated on:

- the failure status being transient (``RETRYABLE_STATUSES``; peer loss, NACK, shutdown and plan
  rejection are final);
- the backend releasing the failed handle (``release()`` True), so nothing of the failed post is
  still pending when the request is posted again;
- the task still being open, and the re-post starting before the retry deadline
  (:func:`retry_deadline`): ``budget_ms`` after the first post, clamped inside the time the receiver
  retains the destination pages (after its transfer timeout it may free or reuse them). Both are
  checked again after the handle's release, the memory relief and the backoff, right before the
  re-post, so a slow step never lets a late write land.

Before every re-post the sender gives memory back to the driver: it releases the transfer map
reserve (:class:`MapReserve`) and, only when the device is nearly out of free memory, empties the
PyTorch cache, so the mapping that failed for lack of memory can succeed. A mapping needs very little
(about 2 MiB of page tables per 8K peer chunks), but PyTorch's expandable segments can take the GPU
down to zero free bytes, and only the driver-side allocation fails then. The driver also reports
"out of memory" for a mapping while the device has plenty of free memory; emptying the PyTorch cache
then gains nothing and unmaps pages PyTorch must map again, and a PyTorch mapping that fails is not
retried. After a recovered transfer the reserve is refilled. The sender allocates the reserve when it
first posts a transfer that can be retried, and releases it at shutdown.

Settings (module constants): ``MAX_RETRIES`` retries per request (posts = 1 + this), a first backoff of
``BACKOFF_MS`` growing x4 per retry, no retry starting later than ``BUDGET_MS`` after the first post,
``torch.cuda.empty_cache()`` before a re-post only when the device has less than ``EMPTY_CACHE_BELOW_MIB``
free, and ``MAP_RESERVE_MB`` of device memory held back from PyTorch for the retries.
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional

from tensorrt_llm.logger import logger

# NIXL status strings (TransferStatus.last_status_str()) that mark a transient post failure. Bounce
# failures never qualify: a bounce status cannot release its handle, and its GRANT/ACK timeout fires
# after requestTimeoutMs (30 s), past any safe retry window.
RETRYABLE_STATUSES = ("NIXL_ERR_BACKEND",)

_MIB = 1 << 20

# Retries per request (posts = 1 + this).
MAX_RETRIES = 4
# First backoff; x4 per retry.
BACKOFF_MS = 20
# No retry starts after this much time since the first post.
BUDGET_MS = 5000
# torch.cuda.empty_cache() before a re-post only when the device has less free memory than this.
EMPTY_CACHE_BELOW_MIB = 1024
# Device memory held back from PyTorch at startup, released to the driver before a re-post.
MAP_RESERVE_MB = 256


class RetryPolicy:
    """The retry settings; tests build it with explicit values."""

    def __init__(
        self,
        max_retries: int = MAX_RETRIES,
        backoff_ms: int = BACKOFF_MS,
        budget_ms: int = BUDGET_MS,
        empty_cache: bool = True,
        empty_cache_below_mib: int = EMPTY_CACHE_BELOW_MIB,
    ):
        self.max_retries = max(0, max_retries)
        self.backoff_ms = max(0, backoff_ms)
        self.budget_ms = max(0, budget_ms)
        self.empty_cache = empty_cache
        self.empty_cache_below_mib = max(0, empty_cache_below_mib)

    def backoff_s(self, retry_index: int) -> float:
        return self.backoff_ms * (4**retry_index) / 1000.0

    def describe(self) -> str:
        return (
            f"max_retries={self.max_retries} backoff_ms={self.backoff_ms} "
            f"budget_ms={self.budget_ms} empty_cache={self.empty_cache} "
            f"empty_cache_below_mib={self.empty_cache_below_mib}"
        )


def is_retryable(detail: Optional[str]) -> bool:
    return bool(detail) and any(marker in detail for marker in RETRYABLE_STATUSES)


class MapReserve:
    """Device memory held outside PyTorch for transfer-agent peer mappings.

    Allocated as physical chunks (cuMemCreate, never mapped) before the first transfer that can be
    retried, so PyTorch's expandable segments cannot grow into it. A retry releases it with cuMemRelease (no
    device synchronization) so the failing mapping finds free memory; a recovered transfer refills it.
    """

    CHUNK_BYTES = 256 * _MIB

    def __init__(self, device_id: int, reserve_mb: int):
        self._device_id = device_id
        self._handles: list = []
        self._lock = threading.Lock()
        self.reserved_bytes = 0
        self._target = max(0, reserve_mb) * _MIB
        try:
            from cuda.bindings import driver as cu
        except ImportError:  # older cuda-python
            from cuda import cuda as cu
        self._cu = cu
        self._prop = cu.CUmemAllocationProp()
        self._prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        self._prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        self._prop.location.id = device_id
        self.refill()

    def refill(self) -> int:
        """Allocate back up to the target; returns the bytes added (stops at the first failure)."""
        added = 0
        with self._lock:
            while self.reserved_bytes < self._target:
                size = min(self.CHUNK_BYTES, self._target - self.reserved_bytes)
                size = -(-size // (2 * _MIB)) * (2 * _MIB)
                err, handle = self._cu.cuMemCreate(size, self._prop, 0)
                if err != self._cu.CUresult.CUDA_SUCCESS:
                    logger.warning(
                        f"KV_XFER_MAP_RESERVE device={self._device_id}: cuMemCreate({size}) failed: "
                        f"{err}; holding {self.reserved_bytes >> 20} MiB"
                    )
                    break
                self._handles.append((handle, size))
                self.reserved_bytes += size
                added += size
        return added

    def release_all(self) -> int:
        """Release every chunk; returns the bytes given back (0 when already empty)."""
        with self._lock:
            handles, self._handles = self._handles, []
            freed = 0
            for handle, size in handles:
                (err,) = self._cu.cuMemRelease(handle)
                if err == self._cu.CUresult.CUDA_SUCCESS:
                    freed += size
                else:
                    logger.warning(f"KV_XFER_MAP_RESERVE cuMemRelease failed: {err}")
            self.reserved_bytes = 0
        return freed


_reserve: Optional[MapReserve] = None
# Set once the reserve was created or its creation failed, so a failure is not retried per transfer.
_reserve_initialized = False
_reserve_lock = threading.Lock()


def init_map_reserve(device_id: int) -> None:
    """Create the process map reserve once; later calls return at once."""
    global _reserve, _reserve_initialized
    if _reserve_initialized:
        return
    with _reserve_lock:
        if _reserve_initialized:
            return
        _reserve_initialized = True
        try:
            _reserve = MapReserve(device_id, MAP_RESERVE_MB)
        except Exception as error:  # the reserve is an aid, never a transfer failure
            logger.warning(f"KV_XFER_MAP_RESERVE disabled: {error}")


def release_map_reserve() -> None:
    """Give the process map reserve back to the driver; a later `init_map_reserve` creates it again."""
    global _reserve, _reserve_initialized
    with _reserve_lock:
        reserve, _reserve = _reserve, None
        _reserve_initialized = False
    if reserve is not None:
        reserve.release_all()


def _device_free_bytes() -> Optional[int]:
    """Free bytes on the current device, or None when they cannot be read."""
    try:
        import torch

        return int(torch.cuda.mem_get_info()[0])
    except Exception:  # the caller treats unknown as low
        return None


def relieve_device_memory(policy: RetryPolicy) -> str:
    """Give memory back to the driver before a re-post; returns a log fragment."""
    parts = []
    with _reserve_lock:
        reserve = _reserve
    if reserve is not None:
        freed = reserve.release_all()
        if freed:
            parts.append(f"reserve_released_mib={freed >> 20}")
    free = _device_free_bytes()
    if policy.empty_cache and free is not None and free >= policy.empty_cache_below_mib * _MIB:
        parts.append(f"cache_kept(free_mib={free >> 20}>={policy.empty_cache_below_mib})")
    elif policy.empty_cache:
        try:
            import torch

            torch.cuda.empty_cache()
            parts.append("empty_cache")
        except Exception as error:
            parts.append(f"empty_cache_failed={error}")
    return "relief=" + ("+".join(parts) or "none")


class RetryStats:
    """Process-wide counters, printed with every retry line."""

    def __init__(self):
        self._lock = threading.Lock()
        self.retries = 0
        self.recovered = 0
        self.exhausted = 0

    def bump(self, field: str) -> tuple[int, int, int]:
        with self._lock:
            setattr(self, field, getattr(self, field) + 1)
            return self.retries, self.recovered, self.exhausted


STATS = RetryStats()


# Share of the receivers' transfer timeout a retry window may span from the first post. The
# receiver's clock starts before that post (when it asked for the KV), so the window must stay well
# inside its timeout.
RECEIVER_TIMEOUT_SHARE = 0.5
# Kept between the last re-post and the end of the destination's retained lifetime.
DEADLINE_MARGIN_S = 1.0


def retry_deadline(
    policy: RetryPolicy,
    started_at: float,
    receiver_timeout_s: Optional[float] = None,
    session_deadline: Optional[float] = None,
) -> float:
    """The latest clock() at which a re-post may start.

    ``budget_ms`` after the first post (``started_at``), clamped to ``RECEIVER_TIMEOUT_SHARE`` of the
    receivers' transfer timeout and to the sender session's own deadline (anchored no earlier than
    the receiver's request), each less ``DEADLINE_MARGIN_S``.
    """
    deadline = started_at + policy.budget_ms / 1000.0
    if receiver_timeout_s is not None and receiver_timeout_s > 0:
        deadline = min(
            deadline,
            started_at + RECEIVER_TIMEOUT_SHARE * receiver_timeout_s - DEADLINE_MARGIN_S,
        )
    if session_deadline is not None:
        deadline = min(deadline, session_deadline - DEADLINE_MARGIN_S)
    return deadline


def _give_up(
    policy: RetryPolicy, detail: Optional[str], retry_index: int, context: str, reason: str
):
    if is_retryable(detail):
        retries, recovered, exhausted = STATS.bump("exhausted")
        logger.error(
            f"KV_XFER_RETRY give_up {context} status={detail} after={retry_index} "
            f"reason={reason} totals(retries={retries} recovered={recovered} "
            f"exhausted={exhausted})"
        )
    return False


def prepare_retry(
    policy: RetryPolicy,
    retry_index: int,
    detail: Optional[str],
    status,
    started_at: float,
    task_open: Callable[[], bool],
    context: str,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    deadline: Optional[float] = None,
) -> bool:
    """Decide whether a failed post may be re-posted, and get ready for it.

    Args:
        policy: Retry knobs.
        retry_index: Retries already made for this request (0 before the first).
        detail: The failed status' last_status_str().
        status: The failed TransferStatus; released here before any retry.
        started_at: clock() at the first post.
        task_open: False once the task was failed or cancelled elsewhere.
        context: Request identity for the log line.
        deadline: The latest clock() at which the re-post may start (see ``retry_deadline``);
            None uses ``budget_ms`` after ``started_at``.

    Returns:
        True when the caller should post the request again now. False means the caller reports the
        failure; once the handle was released nothing of the failed post is pending.
    """
    if deadline is None:
        deadline = started_at + policy.budget_ms / 1000.0
    backoff = policy.backoff_s(retry_index)
    reason = None
    if not is_retryable(detail):
        reason = f"status {detail!r} is not transient"
    elif retry_index >= policy.max_retries:
        reason = f"retries exhausted ({retry_index}/{policy.max_retries})"
    elif clock() + backoff > deadline:
        reason = "retry deadline reached"
    elif not task_open():
        reason = "task already resolved"
    if reason is None:
        release = getattr(status, "release", None)
        if release is None or release() is not True:
            reason = "backend did not release the failed handle"
    if reason is not None:
        return _give_up(policy, detail, retry_index, context, reason)
    relief = relieve_device_memory(policy)
    retries, recovered, exhausted = STATS.bump("retries")
    # Logged before the backoff: nothing that can block runs between the last check and the re-post.
    logger.warning(
        f"KV_XFER_RETRY attempt={retry_index + 1}/{policy.max_retries} {context} status={detail} "
        f"backoff_ms={backoff * 1000.0:.0f} {relief} totals(retries={retries} "
        f"recovered={recovered} exhausted={exhausted})"
    )
    sleep(backoff)
    # The release, the relief, the log line and the sleep can each overrun: the deadline and the task are
    # checked last, so the caller re-posts right after a passing check or not at all.
    if clock() > deadline:
        return _give_up(
            policy, detail, retry_index, context, "retry deadline passed before the re-post"
        )
    if not task_open():
        return _give_up(policy, detail, retry_index, context, "task resolved during the backoff")
    return True


def note_recovered(retry_index: int, context: str) -> None:
    retries, recovered, exhausted = STATS.bump("recovered")
    with _reserve_lock:
        reserve = _reserve
    refilled = reserve.refill() if reserve is not None else 0
    logger.warning(
        f"KV_XFER_RETRY recovered {context} after_retries={retry_index} "
        f"reserve_refilled_mib={refilled >> 20} totals(retries={retries} recovered={recovered} "
        f"exhausted={exhausted})"
    )

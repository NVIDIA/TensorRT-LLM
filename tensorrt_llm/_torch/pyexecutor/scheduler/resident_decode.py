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
"""Resident decode seats with a two-level priority order (disaggregated TP decode).

A disaggregated generation worker that decodes one or two requests per step
holds every admitted request in its forward batch: with ``max_batch_size``
equal to the step size, the router binds new requests to the worker early and
they wait in front of it until a running decode finishes. A long decode then
blocks short requests for its whole output.

This policy separates the two limits. ``max_batch_size`` becomes the number of
*resident* requests (their KV is allocated and received, their sequence slot
is owned), and the forward batch is capped at ``forward_cap`` requests, by
default the largest captured decode CUDA graph. Requests beyond the cap stay
resident and receive their KV while the others decode.

Which requests run is a two-level skip-join multi-level feedback queue:

* level 0: a request with fewer than ``demote_tokens`` output tokens (since
  admission, or since its last boost);
* level 1: a request past that mark (demoted).

Each step orders level-0 requests first (the requests that ran last step first,
then admission order), then level-1 requests the same way, and runs the first
``forward_cap``. A demoted request is never evicted: it keeps its KV, its
sequence slot and its drafter state, and resumes as a plain decode step. A
started request (demoted or not) that has waited ``max_pause_iters`` scheduler
passes is boosted: a demoted one goes back to level 0 for another
``demote_tokens`` tokens, and either one runs ahead of every
other request (the requests that ran last step included) until it has stepped
once, so a started request waits at most ``max_pause_iters`` passes plus one
pass per ``forward_cap`` other requests boosted at the same time.

Every decision uses only values that are identical on every rank of a tensor
parallel group (token counts, admission order, scheduler pass counts), never a
clock, so the ranks always build the same batch.

The demotion mark is ``DEFAULT_DEMOTE_TOKENS`` output tokens (0 keeps every
resident at level 0, a first-come seat) and the boost comes after
``DEFAULT_MAX_PAUSE_ITERS`` scheduler passes without a step (about 60 s at a
6 ms step; 0 disables the boost).
"""

import os
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set

from tensorrt_llm.logger import logger

# Read with the same rule as scheduler_v2: that option orders first-token
# requests ahead of running decodes, which this policy would contradict.
PRIORITIZE_FIRST_TOKEN_ENV = "TLLM_DISAGG_GEN_PRIORITIZE_FIRST_TOKEN"  # nosec B105 - env var name

DEFAULT_DEMOTE_TOKENS = 8000
DEFAULT_MAX_PAUSE_ITERS = 10000

LOG_TAG = "[TPSCHED]"


def resolve_forward_cap(
    *,
    armed: bool,
    is_disagg: bool,
    enable_attention_dp: bool,
    has_pp: bool,
    kv_cache_manager_is_v2: bool,
    max_batch_size: int,
    max_cuda_graph_batch_size: int,
    environ=None,
    warn: bool = True,
) -> int:
    """Return the forward cap S (0: the policy is off).

    On only for a model that opts in (``RuntimeHooks.resident_decode_seats``)
    on a disaggregated worker with KV cache manager V2, without attention DP or
    pipeline parallelism, and only when S is below ``max_batch_size`` (with
    S == max_batch_size there is nothing to hold resident).
    """
    env = os.environ if environ is None else environ
    if not armed:
        return 0
    reasons = []
    if not is_disagg:
        reasons.append("no KV cache transceiver")
    if enable_attention_dp:
        reasons.append("attention DP")
    if has_pp:
        reasons.append("pipeline parallelism")
    if not kv_cache_manager_is_v2:
        reasons.append("KV cache manager V1")
    if env.get(PRIORITIZE_FIRST_TOKEN_ENV, "0") == "1":
        reasons.append(f"{PRIORITIZE_FIRST_TOKEN_ENV}=1")
    if reasons:
        if warn:
            logger.info(f"{LOG_TAG} off: {', '.join(reasons)}")
        return 0
    cap = int(max_cuda_graph_batch_size or 0)
    if cap <= 0 or cap >= max_batch_size:
        if warn:
            logger.info(
                f"{LOG_TAG} idle: forward cap {cap} vs max_batch_size {max_batch_size} "
                f"(raise max_batch_size above the cap to hold requests resident)"
            )
        return 0
    return cap


def num_output_tokens(request) -> int:
    """Output tokens of a generation request (the context's first token included)."""
    try:
        return int(request.get_num_tokens(0)) - int(request.py_prompt_len)
    except (AttributeError, TypeError):
        return int(getattr(request, "py_decoding_iter", 0))


class _Seat:
    __slots__ = (
        "seq",
        "demote_at",
        "paused_iters",
        "started",
        "boost_pending",
    )

    def __init__(self, seq: int, demote_at: int) -> None:
        self.seq = seq
        self.demote_at = demote_at
        self.paused_iters = 0
        self.started = False
        # Boosted and not yet run: goes ahead of every other request, the
        # requests that ran last step included, so the pause bound holds.
        self.boost_pending = False


class ResidentDecodePolicy:
    """Orders a worker's generation requests and caps how many run per step."""

    def __init__(
        self,
        forward_cap: int,
        resident_cap: int,
        demote_tokens: int = DEFAULT_DEMOTE_TOKENS,
        max_pause_iters: int = DEFAULT_MAX_PAUSE_ITERS,
        rank: Optional[int] = None,
        tokens_of: Callable[[object], int] = num_output_tokens,
    ) -> None:
        assert forward_cap >= 1
        self.forward_cap = forward_cap
        self.resident_cap = resident_cap
        self.demote_tokens = demote_tokens
        self.max_pause_iters = max_pause_iters
        self.rank = rank
        self._tokens_of = tokens_of
        self._seats: Dict[int, _Seat] = {}
        self._holders: Set[int] = set()
        self._seq = 0

    @classmethod
    def engage(
        cls, forward_cap: int, resident_cap: int, rank: Optional[int] = None
    ) -> "ResidentDecodePolicy":
        """The policy with the default settings; logs that it is engaged."""
        policy = cls(forward_cap, resident_cap, rank=rank)
        logger.info(
            f"{LOG_TAG} rank {rank}: engaged: resident {resident_cap} scheduled {forward_cap} "
            f"demote T={policy.demote_tokens}"
            + (" (no demotion: first-come seats)" if policy.demote_tokens == 0 else "")
            + f" max pause {policy.max_pause_iters} passes"
            + (" (no boost)" if policy.max_pause_iters == 0 else "")
        )
        return policy

    # ---- per pass ----

    def _level(self, request, seat: _Seat) -> int:
        if self.demote_tokens <= 0:
            return 0
        return 1 if self._tokens_of(request) >= seat.demote_at else 0

    def order(self, candidates: Sequence, live_ids: Iterable[int]) -> List:
        """Return ``candidates`` (generation requests ready to step) in seat order.

        ``live_ids`` are the ids of every request the worker still holds;
        bookkeeping for the others is dropped.
        """
        live = set(live_ids)
        if len(self._seats) > len(live) or any(rid not in live for rid in self._seats):
            for rid in [rid for rid in self._seats if rid not in live]:
                del self._seats[rid]
            self._holders &= live
        keyed = []
        for req in candidates:
            rid = req.py_request_id
            seat = self._seats.get(rid)
            if seat is None:
                self._seq += 1
                seat = self._seats[rid] = _Seat(self._seq, self.demote_tokens)
            level = self._level(req, seat)
            if (
                self.max_pause_iters > 0
                and not seat.boost_pending
                and seat.started
                and seat.paused_iters >= self.max_pause_iters
            ):
                # No starvation: a request paused this long runs next, ahead of
                # every other request; a demoted one also gets another
                # demote_tokens tokens at level 0.
                if level == 1:
                    seat.demote_at = self._tokens_of(req) + self.demote_tokens
                    level = 0
                seat.boost_pending = True
            keyed.append(((not seat.boost_pending, level, rid not in self._holders, seat.seq), req))
        keyed.sort(key=lambda kv: kv[0])
        return [req for _, req in keyed]

    def finish_pass(self, candidates: Sequence, scheduled_ids: Set[int]) -> None:
        """Account the pass: pause and resume bookkeeping and the holders."""
        for req in candidates:
            rid = req.py_request_id
            seat = self._seats.get(rid)
            if seat is None:
                continue
            if rid in scheduled_ids:
                seat.started = True
                seat.boost_pending = False
                seat.paused_iters = 0
            elif seat.started:
                seat.paused_iters += 1
        self._holders = set(scheduled_ids)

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
"""Per-step decode deferral across attention-DP ranks (disaggregated generation workers).

With attention DP every rank decodes its own requests, but the expert-parallel
MoE exchanges tokens inside every layer, so a decode step lasts as long as its
most expensive rank, and the step's CUDA graph is padded on every rank to the
largest request count. Admission balances the ranks when requests arrive; their
departures leave the ranks uneven again, and a running request cannot move.

``plan_decode_deferral`` trims the most expensive rank instead, the decode
counterpart of ``adp_ctx_balance``. From the decode work every rank reports in
the per-iteration rank-state allgather (requests in generation and their KV
tokens), every rank computes the same plan: while skipping one more request on
the rank whose skip shortens the step the most saves more step time than the
skipped request's share of the step (``(fixed + step) / remaining requests``),
that rank holds one request out of this step. A held request keeps its KV, its
sequence slot and its drafter state and runs on a later step from its host
tokens, the same path as a resident decode beyond the forward cap. The
request's own computation is unchanged, but the batches its neighbours run in
change shape, so outputs can differ by batch-shape numerics (accuracy and
acceptance length are unchanged in evaluation). Each rank picks the requests
it holds in rotation (the one held longest ago first, then the longest prompt)
and never holds a request twice within ``min_gap_iters`` scheduler passes.

The step cost model is the one the admission score uses: a padded per-request
term paid at the largest request count, plus a rank-local term per request and
per KV token, with defaults fitted on MiniMax-M3.1 generation steps at 64-80
rows per rank. Holding a request pays off when many requests share a step, so
the policy arms only on generation workers with at least ``min_world`` ranks.

On by default on generation workers with at least ``DEFAULT_MIN_WORLD``
attention-DP ranks, with the default ``DecodeStepCostModel`` and
``DEFAULT_MIN_GAP_ITERS``.

Kept free of executor types so the planner can be tested and replayed on the
CPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from tensorrt_llm.logger import logger

# Smallest attention-DP world that arms the policy.
DEFAULT_MIN_WORLD = 16
# Largest group of most expensive ranks the planner tries holding a request on together.
MAX_GROUP = 4
# Scheduler passes before a held request can be held again.
DEFAULT_MIN_GAP_ITERS = 8

LOG_TAG = "[ADP_DECODE_DEFER]"


@dataclass(frozen=True)
class DecodeStepCostModel:
    """Linear cost of a lockstep attention-DP decode step, in microseconds.

    ``step = padded * max_r n_r + max_r (local * n_r + local_kv * kv_r)``: the
    padded term is the per-request work every rank runs at the largest request
    count (the CUDA graph is padded to it), the local term the rank's own
    attention work. ``fixed_us`` is the rest of the step, which no rank's
    requests change; it sets the share of the step a held request gives up.
    """

    padded_us_per_request: float = 48.7
    local_us_per_request: float = 82.3
    local_us_per_kv_token: float = 0.419e-3
    fixed_us: float = 6800.0
    # A request is held only when the step saving exceeds this many times its
    # break-even share of the step.
    break_even_factor: float = 1.0
    max_per_rank: int = 1

    def __post_init__(self):
        if (
            min(self.padded_us_per_request, self.local_us_per_request, self.local_us_per_kv_token)
            < 0
        ):
            raise ValueError("DecodeStepCostModel coefficients must be non-negative")
        if self.fixed_us < 0:
            raise ValueError(f"fixed_us must be non-negative, got {self.fixed_us}")
        if self.break_even_factor <= 0:
            raise ValueError(f"break_even_factor must be positive, got {self.break_even_factor}")
        if self.max_per_rank < 0:
            raise ValueError(f"max_per_rank must be non-negative, got {self.max_per_rank}")

    def step_us(self, num_requests: Sequence[int], kv_tokens: Sequence[float]) -> float:
        local = max(
            self.local_us_per_request * n + self.local_us_per_kv_token * kv
            for n, kv in zip(num_requests, kv_tokens)
        )
        return self.padded_us_per_request * max(num_requests) + local


def plan_decode_deferral(
    num_requests: Sequence[int],
    kv_tokens: Sequence[int],
    model: DecodeStepCostModel,
    holdable: Optional[Sequence[int]] = None,
    hold_tokens: Optional[Sequence[int]] = None,
) -> List[int]:
    """Return how many generation requests each rank holds out of this step.

    Greedy: each round holds one more request on one rank or on a group of ranks (all ranks tied at
    the largest request count, or the 2..``MAX_GROUP`` most expensive ranks),
    whichever gains the most, while the step saving exceeds
    ``break_even_factor * held * (fixed + step) / remaining``: the step time the
    held requests' own progress is worth. A rank always keeps at least one
    request and holds at most ``max_per_rank``, and at most ``holdable[r]`` when
    given: the requests rank ``r`` can actually hold this pass (see
    ``DecodeDeferPolicy.holdable``), so a group is only planned when every member
    can execute its part. A hold on rank ``r`` removes ``hold_tokens[r]`` KV
    tokens when given (the request the rank will actually hold, see
    ``DecodeDeferPolicy.prepare``), else the rank's mean request ``kv_r / n_r``.
    Ties go to the earlier
    candidate (lower ranks first). The result depends only on the inputs, so
    every rank computes the same plan.
    """
    nr = len(num_requests)
    if nr != len(kv_tokens) or any(x is not None and nr != len(x) for x in (holdable, hold_tokens)):
        raise ValueError(
            "num_requests, kv_tokens, holdable and hold_tokens must have the same length"
        )
    held = [0] * nr
    if nr < 2 or model.max_per_rank == 0:
        return held
    n = [int(x) for x in num_requests]
    kv = [float(x) for x in kv_tokens]
    total = sum(n)
    if total <= 1:
        return held
    mean_kv = [kv[r] / n[r] if n[r] > 0 else 0.0 for r in range(nr)]
    if hold_tokens is not None:
        mean_kv = [min(float(h), kv[r]) for r, h in enumerate(hold_tokens)]
    lr, lc, padded = (
        model.local_us_per_request,
        model.local_us_per_kv_token,
        model.padded_us_per_request,
    )
    cap = [model.max_per_rank] * nr
    if holdable is not None:
        cap = [min(model.max_per_rank, int(h)) for h in holdable]
    step = model.step_us(n, kv)
    k = 0
    while total - k > 1:
        local = [lr * n[r] + lc * kv[r] for r in range(nr)]
        # Ranks by local cost, most expensive first (a stable sort: ties stay in rank order).
        order = sorted(range(nr), key=local.__getitem__, reverse=True)
        top_n = max(n)
        at_top = [r for r in range(nr) if n[r] == top_n]
        movable = [held[r] < cap[r] and n[r] > 1 for r in range(nr)]
        # Candidate moves: one rank, or the ranks tied at the largest request
        # count (the padded term drops only when all of them hold one), or the
        # 2..MAX_GROUP most expensive ranks by local cost (the max moves to the
        # next rank otherwise). A single rank shortens the step only as the most
        # expensive rank or as the only rank at the largest count; any other
        # single costs a request for no saving and is never the best move.
        singles = {order[0]}
        if len(at_top) == 1:
            singles.add(at_top[0])
        groups = [(r,) for r in sorted(singles) if movable[r]]
        tied = tuple(r for r in at_top if movable[r])
        if len(tied) > 1:
            groups.append(tied)
        by_local = []
        for r in order:
            if movable[r]:
                by_local.append(r)
                if len(by_local) == MAX_GROUP:
                    break
        for size in range(2, len(by_local) + 1):
            groups.append(tuple(sorted(by_local[:size])))
        if not groups:
            break
        best = None
        for group in groups:
            if total - k - len(group) < 1:
                continue
            # The local max moves to the most expensive rank outside the group.
            if len(group) == 1:
                rest = local[order[1]] if group[0] == order[0] else local[order[0]]
                max_n = top_n - 1 if len(at_top) == 1 and at_top[0] == group[0] else top_n
            else:
                rest = next((local[r] for r in order if r not in group), float("-inf"))
                max_n = top_n - 1 if all(r in group for r in at_top) else top_n
            held_local = max(lr * (n[r] - 1) + lc * (kv[r] - mean_kv[r]) for r in group)
            after = padded * max_n + max(rest, held_local)
            # Net gain: the step saving minus the held requests' share of the
            # step (each held request gives up one step of its progress).
            net = (step - after) - model.break_even_factor * len(group) * (
                model.fixed_us + step
            ) / (total - k)
            if best is None or net > best[0] + 1e-9:
                best = (net, group, after)
        if best is None or best[0] <= 0:
            break
        _, group, after = best
        for r in group:
            n[r] -= 1
            kv[r] -= mean_kv[r]
            held[r] += 1
        step = after
        k += len(group)
    return held


class DecodeDeferPolicy:
    """One rank's side of the decode deferral: the fleet plan and the rotation of held requests."""

    def __init__(
        self,
        rank: int,
        world: int,
        model: DecodeStepCostModel,
        min_gap_iters: int = DEFAULT_MIN_GAP_ITERS,
        force: int = 0,
    ) -> None:
        self.rank = rank
        self.world = world
        self.model = model
        self.min_gap_iters = min_gap_iters
        self.force = force
        # Requests this rank holds in the next scheduler pass (set by plan, consumed by select).
        self._pending = 0
        self._passes = 0
        # Request id -> scheduler pass it was last held in.
        self._last_held: Dict[int, int] = {}
        # The requests prepare() chose for scheduler pass _prepared_pass.
        self._preselected: List[int] = []
        self._prepared_pass = -1

    @classmethod
    def for_rank(
        cls, rank: int, world: int, pipeline_parallel: bool = False
    ) -> Optional["DecodeDeferPolicy"]:
        """The policy for a generation worker's rank, or None when it stays off.

        Off with pipeline parallelism: its in-flight micro-batches keep requests
        out of the scheduler's candidates, which the reported plan could not see.
        """
        if pipeline_parallel:
            logger.info(f"{LOG_TAG} rank {rank}: off (pipeline parallelism)")
            return None
        min_world = max(2, DEFAULT_MIN_WORLD)
        if world < min_world:
            logger.info(f"{LOG_TAG} rank {rank}: off (attention-DP world {world} < {min_world})")
            return None
        policy = cls(rank, world, DecodeStepCostModel())
        m = policy.model
        logger.info(
            f"{LOG_TAG} rank {rank}: engaged: world {world}, step model padded "
            f"{m.padded_us_per_request:g} + local {m.local_us_per_request:g} us/req + "
            f"{m.local_us_per_kv_token * 1000:g} us/1K KV tok, fixed {m.fixed_us:g} us, "
            f"break-even x{m.break_even_factor:g}, <= {m.max_per_rank} a rank, min gap "
            f"{policy.min_gap_iters} passes"
        )
        return policy

    def prepare(self, requests: Sequence) -> Tuple[int, int]:
        """Choose the requests this rank holds in its next pass, if the fleet plan asks.

        ``requests`` are the rank's requests in generation. The choice rotates:
        the request held longest ago first (never held first), then the longest
        prompt; a request held within ``min_gap_iters`` passes is not eligible;
        at most ``max_per_rank`` (``force`` in test mode); never all of them.
        Returns ``(holdable, hold_tokens)``: how many are chosen and the fewest
        prompt tokens among them, which the rank reports so the fleet plan prices
        exactly the work these holds remove. ``select`` holds only these requests.
        """
        upcoming = self._passes + 1
        never = -(1 << 62)
        eligible = []
        for req in requests:
            rid = req.py_request_id
            last = self._last_held.get(rid, never)
            if upcoming - last <= self.min_gap_iters:
                continue
            eligible.append((last, -int(req.py_orig_prompt_len), rid))
        eligible.sort()
        limit = self.force if self.force else self.model.max_per_rank
        count = max(0, min(limit, len(eligible), len(requests) - 1))
        chosen = eligible[:count]
        self._preselected = [rid for _, _, rid in chosen]
        self._prepared_pass = upcoming
        return count, min((-neg for _, neg, _ in chosen), default=0)

    def plan(
        self,
        num_requests: Sequence[int],
        kv_tokens: Sequence[int],
        holdable: Optional[Sequence[int]] = None,
        hold_tokens: Optional[Sequence[int]] = None,
    ) -> List[int]:
        """Plan the fleet's held requests from the gathered decode work; keep this rank's count."""
        if self.force:
            held = [
                min(self.force, max(0, int(n) - 1), int(h) if holdable is not None else self.force)
                for n, h in zip(num_requests, holdable if holdable is not None else num_requests)
            ]
        else:
            held = plan_decode_deferral(num_requests, kv_tokens, self.model, holdable, hold_tokens)
        self._pending = held[self.rank] if 0 <= self.rank < len(held) else 0
        return held

    def select(self, candidates: Sequence, live_ids: Optional[Set[int]] = None) -> Set[int]:
        """Request ids among ``candidates`` (generation requests ready to step) to hold this pass.

        Holds the planned count of the requests ``prepare`` chose for this pass,
        in its order, and nothing without a fresh plan and preparation. A chosen
        request that is no longer a candidate is not replaced.
        """
        self._passes += 1
        want, self._pending = self._pending, 0
        chosen_ids = self._preselected if self._prepared_pass == self._passes else []
        self._preselected = []
        if live_ids is not None and len(self._last_held) > 4 * max(1, len(live_ids)):
            for rid in [rid for rid in self._last_held if rid not in live_ids]:
                del self._last_held[rid]
        if want <= 0 or len(candidates) <= 1:
            return set()
        want = min(want, len(candidates) - 1)
        present = {req.py_request_id for req in candidates}
        chosen = [rid for rid in chosen_ids if rid in present][:want]
        for rid in chosen:
            self._last_held[rid] = self._passes
        return set(chosen)


# The generation worker's policy: armed by its attention-DP router, read by its
# scheduler (one rank per process). Every router clears it when it is built.
_ACTIVE: Optional[DecodeDeferPolicy] = None


def set_active_policy(policy: Optional[DecodeDeferPolicy]) -> None:
    global _ACTIVE
    _ACTIVE = policy


def active_policy() -> Optional[DecodeDeferPolicy]:
    return _ACTIVE

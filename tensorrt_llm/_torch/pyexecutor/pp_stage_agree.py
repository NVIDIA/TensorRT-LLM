# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E402
"""Pipeline stages agree on the reused prefix of every context chunk (opt-in).

Under pipeline parallelism the first rank schedules each micro-batch and the
other ranks run it. With block reuse each stage owns a different KV pool -- its
own layers, its own sliding-window / full-attention mix, its own eviction
history -- so the prefix a stage can reuse for a new prompt need not be the
prefix the first rank reused. A stage that starts a request at another position
runs its layers on hidden states that the previous stage computed for other
tokens, at other RoPE positions and KV slots: the KV it writes, and that of
every later stage, is silently wrong.

``TLLM_PP_STAGE_AGREE=1`` makes every stage claim the same prefix, exactly:

* **Exact depths.** A reuse claim capped at a depth ``m`` does not always return
  ``m``. The KV core prunes a match to the largest endpoint ``<= m`` at which
  every attention life cycle still holds the pages that endpoint needs: every
  block for full attention; the sink blocks and the blocks of the trailing
  window for a sliding window (``BlockRadixTree::pruneMatch``). The interior
  window pages of a committed prompt are usually gone, so on a stage with
  sliding-window layers a cap at an interior depth comes back shorter. The
  depth every stage can claim exactly is therefore found by asking each stage
  to claim a proposed depth: the first rank proposes its own claim; each
  follower claims at most that and answers what it got; if some stage got less,
  the first rank claims at most the smallest answer itself and proposes what it
  got. A round can only lower the depth, and no round goes below the largest
  depth valid on every stage, so the rounds stop there; depth 0 is valid
  everywhere.
* **Held claims.** The claims are *reservations*: KV caches created with the
  reuse match but not resumed. A created cache holds the pages of its matched
  prefix: a held page is never dropped (it can still move down to a lower cache
  tier, and stays where it is on the last one), so nothing evicts the agreed
  prefix between a stage's answer and the chunk; admitting the chunk resumes
  the reservation at exactly the agreed depth. The number of outstanding
  reservations is bounded (``max_reserved``).
* **Given back under page pressure.** Held prefixes that fill the last cache
  tier would leave no room for any chunk (every admission refused, the V2
  scheduler's deadlock check firing). When the first rank's pass schedules
  nothing and the pool refused pages, or a pass preempts or pauses a request,
  the first rank halves the outstanding reservations (unconfirmed ones and the
  newest first, never the oldest one) and lowers the bound with them; each pass
  without pressure raises the bound by one again. When the only reservation is
  itself refused pages in such a pass, it is given back too and tried again
  after every other waiting first chunk, after one pass with no reservation at
  all. Followers drop a reservation when the schedule message carries ``None``
  for it, so a follower never holds a reservation the first rank gave back
  before that message.
* **Followers' page pressure.** The same request pins different pages on
  different stages (an all-sliding-window stage keeps only a window of a
  prefix, a full-attention stage all of it), so the first rank's pool does not
  show a follower's pressure. A follower that already holds a reservation
  declines a further one that would leave it less room than one more first
  chunk needs: it releases it and answers that it claimed nothing, which the
  first rank treats as a failed proposal (asked again) and as a pass under
  page pressure (the halving above, the declined ones given back first). A
  follower never declines its only reservation -- with one reservation it pins
  the prefix a stock admission would claim -- so once the first rank is down
  to one reservation, the followers confirm it.
* **No new coupling.** Proposals ride on the schedule message (first rank to
  followers, every iteration). Answers ride on one small point-to-point report
  per follower and iteration, sent once the follower adopted that iteration's
  schedule; the first rank receives it ``lag`` iterations later
  (``probe_lag``), by which time the sample-state relay has already made it
  wait for the followers to get that far, so in steady state the receive does
  not block. A blocking collective at the top of each iteration would instead
  make the first rank wait for the last stage's previous micro-batch.
* Answers carry the iteration of the proposal they answer, so an answer to a
  proposal given back and made again at the same depth is not taken for an
  answer to the new one.
* The first rank holds a first chunk out of its scheduler pass until every stage
  confirmed the same depth, admits it capped at that depth, and takes it back
  out of the batch if its own claim landed elsewhere (a failed admission
  released its reservation and the fresh claim found less). Followers adopt the
  chunk from their reservation, and every context chunk's ``(position, size)``
  is compared with the first rank's.
* Context blocks are committed up to the end of the chunk being handled, not
  the live cursor, which under PP is ahead of it.
* **Followers release first (opt-in).** The first rank applies a lowered or
  dropped reservation in ``step``, before its scheduler pass; a follower applies
  the same proposal only after it adopted that pass's batch. Without a cache
  tier below the GPU a held prefix counts as used, so for that one iteration a
  follower holds pages the first rank no longer held when it admitted the
  batch, and the KV core's resume gate (``max_util_for_resume``) can refuse a
  reserved first chunk the first rank resumed. With
  ``TLLM_PP_FOLLOWER_EARLY_RELEASE=1`` a follower applies the releasing part of
  the message -- drops, and proposals below the depth it holds -- before it
  adopts the batch (``pre_release``); no such proposal is for a request in that
  batch. Its answers are unchanged (``answer_proposals`` does not claim them
  again).
* **Shortest-uncached-first reservations (opt-in).** The first rank makes new
  reservations in arrival order, and holds every waiting first chunk without a
  confirmed reservation out of its scheduler pass, so the scheduler's
  shortest-prefill-first order only ever sees the ``max_reserved`` oldest
  first chunks. Under a long admission queue a warm follow-up turn then waits
  behind cold prompts until its prefix is evicted. With
  ``TLLM_PP_STAGE_AGREE_SPF_ORDER=1`` the first rank instead reserves the
  waiting first chunks with the fewest uncached tokens first (one prefix probe
  per request, memoized and refreshed by the reservation's own claim). A first
  chunk that has waited ``TLLM_PP_STAGE_AGREE_SPF_MAX_WAIT_ITERS`` iterations is
  aged and goes ahead of the others in arrival order, but at most
  ``TLLM_PP_STAGE_AGREE_SPF_AGED_SLOTS`` aged ones hold a reservation at a time,
  so a queue that waits longer than the aging bound does not fall back to
  arrival order. Only the order of new reservations changes; the protocol, the
  followers and the give-back under pressure (which keeps the first reservation
  of that order) do not.
* **Age lead (opt-in, fairness).** With the shortest-uncached-first
  order on, the scheduler's ``TRTLLM_SCHED_SPF_MAX_AGE_PASSES`` N > 0 (unset:
  off) puts every first
  chunk that has waited N or more iterations ahead of all others, oldest first,
  without the aged-slot quota (that quota still bounds the ones aged by the
  shorter SPF wait). The bound on outstanding reservations is unchanged, so
  the lead only decides who takes the next free reservation. Length-blind:
  only arrival iterations decide it. Order-only: what each request computes is
  unchanged. ``age_lead_reserved`` / ``age_lead_jumped`` count the lead's
  reservations and those it moved ahead of the SPF order.

Unset, none of this runs and the PP loop is unchanged.
"""

import os
from collections import deque
from typing import Any, Callable, Deque, Dict, Iterable, List, Mapping, Optional, Set, Tuple

PP_STAGE_AGREE_ENV = "TLLM_PP_STAGE_AGREE"
PP_STAGE_AGREE_MAX_RESERVED_ENV = "TLLM_PP_STAGE_AGREE_MAX_RESERVED"

# Opt-in: the first PP rank sends each context request's position and chunk
# size with its schedule, and every other rank runs exactly the first rank's
# batch (``PyExecutor._pp_adopt_leader_schedule``): it adopts those chunks and,
# with KV cache manager V2, allocates generation steps its own pass skipped and
# undoes what its pass allocated outside the batch. Only the scheduling ranks
# read it (rank 0, or every first-stage rank under attention DP); the other
# ranks act on what the schedule carries. ``TLLM_PP_STAGE_AGREE=1`` builds on
# it and turns it on.
PP_ADOPT_LEADER_SCHEDULE_ENV = "TLLM_PP_ADOPT_LEADER_SCHEDULE"

# Opt-in: a pipeline stage whose own layers are all sliding-window keeps its
# quota in the KV cache manager V2 cross-rank capacity sync instead of being
# clamped to its fixed cost (``KVCacheManagerV2``). Only all-SWA stages read
# it. Adoption of the first rank's batch (either knob above) turns it on, as an
# all-SWA stage clamped to its fixed cost cannot allocate the chunks it adopts.
PP_SWA_STAGE_KEEP_QUOTA_ENV = "TLLM_PP_SWA_STAGE_KEEP_QUOTA"

# Opt-in: the first PP rank also sends the order in which its scheduler pass
# allocated the context chunks of the batch, and the other ranks adopt the
# chunks in that order (``PyExecutor._pp_adopt_leader_schedule``) rather than in
# the batch order. The batch order puts non-last chunks before last chunks
# (``KVCacheV2Scheduler._sort_requests``), so without it a follower can grow a
# started prompt before it resumes a reserved first chunk that the first rank
# resumed first. A KV cache resume is refused above a pool utilization
# (``max_util_for_resume``) rather than when it does not fit, so that order
# matters. Only takes effect where the first rank sends its chunks
# (``pp_adopt_leader_schedule_enabled``).
PP_ADOPT_IN_ADMISSION_ORDER_ENV = "TLLM_PP_ADOPT_IN_ADMISSION_ORDER"

# Opt-in: a follower applies the drops and the lowered depths of the schedule
# message's reuse proposals before it adopts that message's batch
# (``PPStageAgreement.pre_release``), as the first rank applied them before its
# scheduler pass, rather than after the adoption (``answer_proposals``). Only
# takes effect with ``TLLM_PP_STAGE_AGREE=1`` on a non-first PP rank.
PP_FOLLOWER_EARLY_RELEASE_ENV = "TLLM_PP_FOLLOWER_EARLY_RELEASE"

# Opt-in: the first rank makes new reservations shortest-uncached-first rather
# than in arrival order (``PPStageAgreement._reservation_order``). Only the first
# rank reads it, and only with block reuse and ``TLLM_PP_STAGE_AGREE=1``.
PP_STAGE_AGREE_SPF_ORDER_ENV = "TLLM_PP_STAGE_AGREE_SPF_ORDER"
# Iterations a first chunk waits before it is aged (goes ahead in arrival
# order). Unset: ``TRTLLM_SCHED_SPF_MAX_WAIT_PASSES``, else
# ``DEFAULT_SPF_MAX_WAIT_ITERATIONS``.
PP_STAGE_AGREE_SPF_MAX_WAIT_ENV = "TLLM_PP_STAGE_AGREE_SPF_MAX_WAIT_ITERS"
SCHED_SPF_MAX_WAIT_PASSES_ENV = "TRTLLM_SCHED_SPF_MAX_WAIT_PASSES"
DEFAULT_SPF_MAX_WAIT_ITERATIONS = 512
# At most this many aged first chunks hold a reservation at a time. Unset:
# a quarter of ``max_reserved``, at least 1.
PP_STAGE_AGREE_SPF_AGED_SLOTS_ENV = "TLLM_PP_STAGE_AGREE_SPF_AGED_SLOTS"
# Age lead: iterations after which a waiting first chunk leads every other one
# in arrival order, outside the aged-slot quota:
# ``TRTLLM_SCHED_SPF_MAX_AGE_PASSES`` (the scheduler's age lead), else 0 (off).
SCHED_SPF_MAX_AGE_PASSES_ENV = "TRTLLM_SCHED_SPF_MAX_AGE_PASSES"

# Default bound on the first chunks the first rank has proposed or confirmed but
# not admitted yet. Each holds its matched prefix pages on every stage (never
# dropped; pinned where they are on the last cache tier) and one KV index slot,
# so the bound caps what reservations can pin; it needs to cover what the first
# rank admits in about ``lag`` iterations.
DEFAULT_MAX_RESERVED = 16

# The first rank logs, at INFO, this many admitted first chunks on which the
# stages disagreed; later ones are only counted in the summary logged when the
# PP loop ends.
MAX_LOGGED_DISAGREEMENTS = 16

# Every rank logs, at INFO, the pages this many of its reservations pin
# ("PP stage agreement: reservation pins ..."), per pool group and cache level.
MAX_LOGGED_PINS = 16

# Set on a request to cap its next first-chunk reuse claim
# (read by KVCacheManagerV2.prepare_context and KVCacheV2Scheduler).
REUSE_CAP_ATTR = "py_pp_reuse_cap"

# Set on a request while it holds a reservation: the depth reserved, which
# KVCacheManagerV2.probe_context_reuse reports for it (the shortest-prefill-first
# order would otherwise see a request holding a cache as one with no reuse).
RESERVED_DEPTH_ATTR = "py_pp_reserved_depth"


def pp_stage_agree_requested(environ: Optional[Mapping[str, str]] = None) -> bool:
    """Whether ``TLLM_PP_STAGE_AGREE=1`` is set.

    Args:
        environ: environment to read (default ``os.environ``).
    """
    environ = os.environ if environ is None else environ
    return environ.get(PP_STAGE_AGREE_ENV, "0").strip() == "1"


def pp_adopt_leader_schedule_enabled(
    pp_size: int, environ: Optional[Mapping[str, str]] = None
) -> bool:
    """Whether the non-first PP ranks run the first rank's batch.

    On with ``pp_size > 1`` and ``TLLM_PP_ADOPT_LEADER_SCHEDULE=1`` or
    ``TLLM_PP_STAGE_AGREE=1``.

    Args:
        pp_size: pipeline-parallel size.
        environ: environment to read (default ``os.environ``).
    """
    environ = os.environ if environ is None else environ
    return pp_size > 1 and (
        environ.get(PP_ADOPT_LEADER_SCHEDULE_ENV, "0").strip() == "1"
        or pp_stage_agree_requested(environ)
    )


def pp_swa_stage_keep_quota_enabled(
    pp_size: int, environ: Optional[Mapping[str, str]] = None
) -> bool:
    """Whether an all-sliding-window pipeline stage keeps its KV quota.

    On with ``pp_size > 1`` and ``TLLM_PP_SWA_STAGE_KEEP_QUOTA=1``, or whenever
    ``pp_adopt_leader_schedule_enabled`` is.

    Args:
        pp_size: pipeline-parallel size.
        environ: environment to read (default ``os.environ``).
    """
    environ = os.environ if environ is None else environ
    return pp_size > 1 and (
        environ.get(PP_SWA_STAGE_KEEP_QUOTA_ENV, "0").strip() == "1"
        or pp_adopt_leader_schedule_enabled(pp_size, environ)
    )


def pp_adopt_in_admission_order_enabled(
    pp_size: int, environ: Optional[Mapping[str, str]] = None
) -> bool:
    """Whether the non-first PP ranks adopt the first rank's chunks in its allocation order.

    On with ``TLLM_PP_ADOPT_IN_ADMISSION_ORDER=1`` whenever
    ``pp_adopt_leader_schedule_enabled`` is.

    Args:
        pp_size: pipeline-parallel size.
        environ: environment to read (default ``os.environ``).
    """
    environ = os.environ if environ is None else environ
    return pp_adopt_leader_schedule_enabled(pp_size, environ) and (
        environ.get(PP_ADOPT_IN_ADMISSION_ORDER_ENV, "0").strip() == "1"
    )


def pp_follower_early_release_requested(environ: Optional[Mapping[str, str]] = None) -> bool:
    """Whether ``TLLM_PP_FOLLOWER_EARLY_RELEASE=1`` is set (whether or not it takes effect)."""
    environ = os.environ if environ is None else environ
    return environ.get(PP_FOLLOWER_EARLY_RELEASE_ENV, "0").strip() == "1"


def pp_follower_early_release_enabled(
    pp_size: int, environ: Optional[Mapping[str, str]] = None
) -> bool:
    """Whether PP followers apply released reservations before adopting the batch.

    On with ``TLLM_PP_FOLLOWER_EARLY_RELEASE=1`` when ``pp_size > 1`` and
    ``TLLM_PP_STAGE_AGREE=1``; the executor applies it on the non-first ranks
    only, and only with block reuse (``PPStageAgreement.reuse_enabled``).

    Args:
        pp_size: pipeline-parallel size.
        environ: environment to read (default ``os.environ``).
    """
    environ = os.environ if environ is None else environ
    return (
        pp_size > 1
        and pp_stage_agree_requested(environ)
        and pp_follower_early_release_requested(environ)
    )


def requested_max_reserved(environ: Optional[Mapping[str, str]] = None) -> int:
    """``TLLM_PP_STAGE_AGREE_MAX_RESERVED``, or ``DEFAULT_MAX_RESERVED`` when unset.

    Args:
        environ: environment to read (default ``os.environ``).

    Raises:
        ValueError: the value is not a positive integer.
    """
    environ = os.environ if environ is None else environ
    raw = environ.get(PP_STAGE_AGREE_MAX_RESERVED_ENV, "").strip()
    if not raw:
        return DEFAULT_MAX_RESERVED
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{PP_STAGE_AGREE_MAX_RESERVED_ENV}={raw!r} is not an integer") from None
    if value < 1:
        raise ValueError(f"{PP_STAGE_AGREE_MAX_RESERVED_ENV}={value} must be at least 1")
    return value


def _read_int_env(environ: Mapping[str, str], name: str, minimum: int) -> Optional[int]:
    """The integer value of ``name``, or None when unset or empty.

    Raises:
        ValueError: the value is not an integer, or is below ``minimum``.
    """
    raw = environ.get(name, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not an integer") from None
    if value < minimum:
        raise ValueError(f"{name}={value} must be at least {minimum}")
    return value


def pp_stage_agree_spf_order_enabled(environ: Optional[Mapping[str, str]] = None) -> bool:
    """Whether ``TLLM_PP_STAGE_AGREE_SPF_ORDER=1`` is set.

    Args:
        environ: environment to read (default ``os.environ``).
    """
    environ = os.environ if environ is None else environ
    return environ.get(PP_STAGE_AGREE_SPF_ORDER_ENV, "0").strip() == "1"


def requested_spf_max_wait_iterations(environ: Optional[Mapping[str, str]] = None) -> int:
    """Iterations before a waiting first chunk is aged in the reservation order.

    ``TLLM_PP_STAGE_AGREE_SPF_MAX_WAIT_ITERS``, else the scheduler's
    ``TRTLLM_SCHED_SPF_MAX_WAIT_PASSES``, else ``DEFAULT_SPF_MAX_WAIT_ITERATIONS``.

    Args:
        environ: environment to read (default ``os.environ``).

    Raises:
        ValueError: a set value is not a non-negative integer.
    """
    environ = os.environ if environ is None else environ
    for name in (PP_STAGE_AGREE_SPF_MAX_WAIT_ENV, SCHED_SPF_MAX_WAIT_PASSES_ENV):
        value = _read_int_env(environ, name, 0)
        if value is not None:
            return value
    return DEFAULT_SPF_MAX_WAIT_ITERATIONS


def requested_age_lead_iterations(environ: Optional[Mapping[str, str]] = None) -> int:
    """Iterations after which a waiting first chunk leads the reservation order (0: off).

    The scheduler's ``TRTLLM_SCHED_SPF_MAX_AGE_PASSES``, else 0.

    Raises:
        ValueError: a set value is not a non-negative integer.
    """
    environ = os.environ if environ is None else environ
    for name in (SCHED_SPF_MAX_AGE_PASSES_ENV,):
        value = _read_int_env(environ, name, 0)
        if value is not None:
            return value
    return 0


def requested_spf_aged_slots(max_reserved: int, environ: Optional[Mapping[str, str]] = None) -> int:
    """Reservations aged first chunks may hold at a time.

    ``TLLM_PP_STAGE_AGREE_SPF_AGED_SLOTS``, else ``max(1, max_reserved // 4)``.

    Args:
        max_reserved: the bound on outstanding reservations.
        environ: environment to read (default ``os.environ``).

    Raises:
        ValueError: a set value is not a positive integer.
    """
    environ = os.environ if environ is None else environ
    value = _read_int_env(environ, PP_STAGE_AGREE_SPF_AGED_SLOTS_ENV, 1)
    return max(1, max_reserved // 4) if value is None else value


def reuse_cap(req: Any) -> Optional[int]:
    """The cross-stage reuse cap set on ``req``, or None."""
    return getattr(req, REUSE_CAP_ATTR, None)


def set_reuse_cap(req: Any, cap: Optional[int]) -> None:
    """Cap (or, with None, uncap) the next first-chunk reuse claim of ``req``."""
    setattr(req, REUSE_CAP_ATTR, cap)


def reserved_depth(req: Any) -> Optional[int]:
    """The depth ``req`` holds a reservation at, or None."""
    return getattr(req, RESERVED_DEPTH_ATTR, None)


def set_reserved_depth(req: Any, depth: Optional[int]) -> None:
    """Record (or, with None, clear) the depth of the reservation ``req`` holds."""
    setattr(req, RESERVED_DEPTH_ATTR, depth)


def is_waiting_context(req: Any) -> bool:
    """A context-init request other than a dummy: its prefix may be claimed later."""
    return (
        bool(getattr(req, "is_context_init_state", False))
        and not getattr(req, "is_dummy_request", False)
        and not getattr(req, "is_attention_dp_dummy", False)
    )


def is_waiting_first_chunk(req: Any) -> bool:
    """A waiting context request whose first chunk has not run yet."""
    return is_waiting_context(req) and req.is_first_context_chunk


def probe_lag(relay_lag: int) -> int:
    """Iterations between a follower's report and the first rank's receive of it.

    Before it schedules iteration ``t``, the first rank has received the sample
    state that the last stage relayed at iteration ``t + 1 - relay_lag``
    (``pp_ring.relay_lag``); every other follower is at least as far as the last
    stage. A report sent in that iteration has therefore arrived.

    Args:
        relay_lag: the sample-state relay lag of the ring.
    """
    return max(relay_lag - 1, 1)


# A reservation callback: claim the prefix of ``req`` capped at ``cap`` (None:
# uncapped) as a held, not resumed, cache -- dropping any reservation ``req``
# held before -- and return the depth claimed, or None when no cache could be
# created this iteration.
Reserve = Callable[[Any, Optional[int]], Optional[int]]

# One follower answer: (proposed depth, depth claimed or None, the stage's own
# uncapped reusable prefix or None).
Answer = Tuple[int, Optional[int], Optional[int]]


class PPStageAgreement:
    """One rank's state of the cross-stage reuse agreement.

    The executor drives it once per PP loop iteration. The first rank, before
    scheduling: ``accept`` the reports ``reports_due`` names, then ``step``
    (finish rounds, start new ones, get the requests to hold); after its
    scheduler pass: ``check_admitted`` per first chunk, then ``relieve`` (give
    reservations back under page pressure); into the schedule message:
    ``take_proposals``. A follower, after adopting the schedule:
    ``answer_proposals``, then send ``build_report``.

    Args:
        pp_rank: this rank's pipeline stage.
        pp_size: pipeline-parallel size.
        lag: iterations between a report and its receive (``probe_lag``).
        reuse_enabled: whether block reuse is on; without it every stage starts
            every prompt at position 0 and no report is exchanged.
        max_reserved: bound on proposed or confirmed, unadmitted first chunks.
        uncached_estimate: first rank, ``TLLM_PP_STAGE_AGREE_SPF_ORDER=1``: the
            uncached tokens of a waiting first chunk (prompt length minus this
            rank's reusable prefix, at least 1). With it, new reservations go
            shortest-uncached-first (``_reservation_order``); None keeps the
            arrival order.
        max_wait_iterations: iterations a first chunk waits before it is aged
            (only with ``uncached_estimate``).
        aged_slots: reservations aged first chunks may hold at a time (only with
            ``uncached_estimate``; default ``max(1, max_reserved // 4)``).
        age_lead_iterations: N > 0: a first chunk waiting N or more iterations
            leads the order, oldest first, outside the aged-slot quota (only
            with ``uncached_estimate``); 0 is off.
    """

    def __init__(
        self,
        pp_rank: int,
        pp_size: int,
        lag: int,
        reuse_enabled: bool,
        max_reserved: int = DEFAULT_MAX_RESERVED,
        uncached_estimate: Optional[Callable[[Any], int]] = None,
        max_wait_iterations: int = DEFAULT_SPF_MAX_WAIT_ITERATIONS,
        aged_slots: Optional[int] = None,
        age_lead_iterations: int = 0,
    ):
        if pp_size < 2:
            raise ValueError("the PP stage agreement needs pipeline_parallel_size > 1")
        if lag < 1:
            raise ValueError(f"report lag {lag} must be at least 1")
        if max_reserved < 1:
            raise ValueError(f"max_reserved {max_reserved} must be at least 1")
        if max_wait_iterations < 0:
            raise ValueError(f"max_wait_iterations {max_wait_iterations} must be at least 0")
        if aged_slots is not None and aged_slots < 1:
            raise ValueError(f"aged_slots {aged_slots} must be at least 1")
        if age_lead_iterations < 0:
            raise ValueError(f"age_lead_iterations {age_lead_iterations} must be at least 0")
        self.pp_rank = pp_rank
        self.pp_size = pp_size
        self.lag = lag
        self.reuse_enabled = reuse_enabled
        self.max_reserved = max_reserved
        self.iteration = 0
        # First rank: the depth proposed per request, the followers' answers to
        # it (stage -> depth claimed, or None), the depths every stage
        # confirmed, and the proposals for the next schedule message (request
        # id -> depth, or None: drop the reservation).
        self._proposed: Dict[int, int] = {}
        self._answers: Dict[int, Dict[int, Optional[int]]] = {}
        self._confirmed: Dict[int, int] = {}
        self._outgoing: Dict[int, Optional[int]] = {}
        # First rank, per request being agreed: its own first claim, the
        # followers' own uncapped prefixes (first answers), the extra rounds.
        self._first_depth: Dict[int, int] = {}
        self._follower_prefixes: Dict[int, Dict[int, int]] = {}
        self._rounds: Dict[int, int] = {}
        # First rank, per request: the iteration its current proposal went
        # out (answers from other iterations are stale), and the order its
        # reservation started in (the newest are given back first).
        self._proposed_at: Dict[int, int] = {}
        self._started: Dict[int, int] = {}
        self._num_started = 0
        # First rank, page pressure (``relieve``): the bound on outstanding
        # reservations, below ``max_reserved`` after pressure; the requests
        # refused pages while holding the only reservation, tried again after
        # every other waiting first chunk; whether the next step makes no new
        # reservation; this step's order of the waiting first chunks; and
        # whether a full sweep found none admissible alone (the deadlock check
        # then counts the held first chunks, see ``exhausted``).
        self.budget = max_reserved
        self._tried_alone: Dict[int, None] = {}
        self._skip_new = False
        self._order: List[int] = []
        self.exhausted = False
        self._exhausted_waiting: frozenset = frozenset()
        self.num_pressure_passes = 0
        self.num_given_back = 0
        self.num_refused_alone = 0
        self.num_sweeps = 0
        # First rank: requests whose current proposal a follower declined for
        # lack of room (``relieve`` reads them), and the total received.
        self._declined: Set[int] = set()
        self.num_declines_received = 0
        # Followers: the answers for this iteration's report, the reservations
        # declined for lack of room in it, and isend handles the first rank may
        # not have matched yet.
        self._answers_out: Dict[int, Answer] = {}
        self._declined_out: List[int] = []
        # Followers, optimistic admission (below):
        # the optimistic first chunks this follower ran over pages it could not
        # claim in the iteration being answered.
        self._poisoned_out: List[int] = []
        self.num_declined = 0
        # Followers, TLLM_PP_FOLLOWER_EARLY_RELEASE=1 (``pre_release``): the
        # proposals of the current message already applied before the
        # adoption (request id -> depth claimed, or None for a drop), and
        # counters for the summary.
        self._pre_applied: Dict[int, Optional[int]] = {}
        self.num_early_releases = 0
        self.num_early_lowerings = 0
        self.max_early_lowered_by = 0
        self.num_early_skipped_in_batch = 0
        # Every rank: reservations whose pinned pages were logged.
        self.num_pin_logs = 0
        self.pending_sends: Deque[Any] = deque()
        self.num_held = 0
        # First-rank accounting of the admitted first chunks.
        self.num_admitted = 0
        self.num_followers_disagreed = 0
        self.num_leader_below = 0
        self.max_follower_spread = 0
        self.num_lowered = 0
        self.max_lowered_by = 0
        self.num_extra_rounds = 0
        self.num_undone = 0
        self.num_retries = 0
        # First rank: agreed requests dropped because another gate held them (``drop_held``).
        self.num_dropped_held = 0
        self._num_logged = 0
        # Opt-in per-stage counters (TRTLLM_PP_CTX_DIAG=1, pp_ctx_diag.py), set
        # by the executor; None leaves every step as it is.
        self.diag: Optional[Any] = None
        # First rank, TLLM_PP_STAGE_AGREE_SPF_ORDER=1: the uncached-token
        # estimate, the aging bound and the aged share of the reservations; per
        # waiting first chunk, the iteration it was first seen waiting and its
        # memoized uncached tokens; counters for the summary.
        self.uncached_estimate = uncached_estimate
        self.max_wait_iterations = max_wait_iterations
        self.aged_slots = max(1, max_reserved // 4) if aged_slots is None else aged_slots
        self._first_seen: Dict[int, int] = {}
        self._uncached: Dict[int, int] = {}
        self.num_out_of_order = 0
        self.num_aged_reserved = 0
        self.num_probes = 0
        # Age lead: the bound, the leads this step's order moved ahead of
        # the order without it, and counters (reservations made for a lead, and
        # those made ahead of the order without the lead).
        self.age_lead_iterations = age_lead_iterations
        self._lead_jumps: Set[int] = set()
        self.num_lead_reserved = 0
        self.num_lead_jumped = 0
        # First rank, opt-in (TLLM_KV_STORE_TIER_ADMIT_RESIDENT=1, store_admit_gate.py), set by
        # the executor: whether a waiting first chunk still waits for store reads; such chunks are
        # reserved after the others (aged ones and the refused-alone tail keep their places).
        # None leaves the order as it is.
        self.deprioritize: Optional[Callable[[int], bool]] = None
        self.num_deprioritized = 0
        # First rank, optimistic admission (below; off in this build),
        # set by the executor: the optimistic admission of first chunks the
        # agreement holds nothing for. None keeps every first chunk agreed first.
        self.optimistic: Optional[Any] = None

    def _deprioritized_last(self, request_ids: List[int]) -> List[int]:
        """``request_ids`` with the ones ``deprioritize`` marks moved to the end, order kept."""
        if self.deprioritize is None:
            return request_ids
        front = [r for r in request_ids if not self.deprioritize(r)]
        if len(front) == len(request_ids):
            return request_ids
        back = [r for r in request_ids if self.deprioritize(r)]
        self.num_deprioritized += len(back)
        return front + back

    @property
    def spf_order(self) -> bool:
        """Whether new reservations go shortest-uncached-first."""
        return self.uncached_estimate is not None

    def _uncached_tokens(self, req: Any) -> int:
        """The memoized uncached tokens of a waiting first chunk (probed once)."""
        request_id = req.py_request_id
        estimate = self._uncached.get(request_id)
        if estimate is None:
            self.num_probes += 1
            estimate = self._uncached[request_id] = self.uncached_estimate(req)
        return estimate

    def _is_aged(self, request_id: int) -> bool:
        return self.iteration - self._first_seen[request_id] >= self.max_wait_iterations

    def is_lead_aged(self, request_id: int) -> bool:
        """Whether a waiting first chunk has waited the age-lead bound (False when off or unseen)."""
        if self.age_lead_iterations <= 0 or not self.spf_order:
            return False
        first_seen = self._first_seen.get(request_id)
        return first_seen is not None and self.iteration - first_seen >= self.age_lead_iterations

    def _reservation_order(self, waiting: Mapping[int, Any]) -> List[int]:
        """This step's order of the waiting first chunks for new reservations.

        Without ``uncached_estimate``: arrival order. With it: the aged first
        chunks in arrival order -- those already holding a reservation, and
        new ones while fewer than ``aged_slots`` aged ones hold one --, then
        every other one by (uncached tokens, arrival). Either way the ones
        refused pages while holding the only reservation come last, in the
        order they were refused.
        """
        fresh = [r for r in waiting if r not in self._tried_alone]
        tail = list(self._tried_alone)
        if not self.spf_order:
            return self._deprioritized_last(fresh) + tail
        lead = [r for r in fresh if self.is_lead_aged(r)] if self.age_lead_iterations > 0 else []
        if lead:
            # Age lead: these go first, oldest first, outside the aged-slot quota;
            # the quota and SPF below order the others exactly as without them.
            base = self._spf_order_of([r for r in fresh if r not in set(lead)], waiting)
            without = self._spf_order_of(fresh, waiting)
            position = {r: i for i, r in enumerate(without)}
            self._lead_jumps = {r for i, r in enumerate(lead) if position[r] > i}
            return lead + base + tail
        self._lead_jumps = set()
        return self._spf_order_of(fresh, waiting) + tail

    def _spf_order_of(self, fresh: List[int], waiting: Mapping[int, Any]) -> List[int]:
        """*fresh* in the shortest-uncached-first order with the aged-slot quota (no age lead)."""
        aged = [r for r in fresh if self._is_aged(r)]
        held_aged = {r for r in aged if r in self._proposed or r in self._confirmed}
        quota = max(self.aged_slots - len(held_aged), 0)
        new_aged = [r for r in aged if r not in held_aged][:quota]
        first = held_aged.union(new_aged)
        arrival = {r: i for i, r in enumerate(fresh)}
        rest = sorted(
            (r for r in fresh if r not in first),
            key=lambda r: (self._uncached_tokens(waiting[r]), arrival[r]),
        )
        return [r for r in aged if r in first] + self._deprioritized_last(rest)

    @property
    def follower_stages(self) -> List[int]:
        return list(range(1, self.pp_size))

    def reports_due(self) -> Optional[int]:
        """Iteration whose follower reports the first rank receives now, or None."""
        due = self.iteration - self.lag
        return due if due >= 0 else None

    def reports_in_flight(self) -> int:
        """Reports per follower sent but not yet received by the first rank."""
        return min(self.lag, self.iteration)

    # ------------------------------------------------------------- first rank

    def accept(self, stage: int, report: Mapping[str, Any], expected_iteration: int) -> None:
        """Record a follower's report on the first rank.

        An answer counts only if it answers the proposal currently out for its
        request -- the same depth, sent in the iteration the report answers --;
        answers to an abandoned proposal are dropped, also when a later proposal
        has the same depth.

        Raises:
            RuntimeError: the report is not the one due now, i.e. the ranks ran
                different numbers of loop iterations.
        """
        if report["iteration"] != expected_iteration:
            raise RuntimeError(
                f"PP stage {stage} sent its reuse report of iteration "
                f"{report['iteration']}, but the first rank expected iteration "
                f"{expected_iteration}; the pipeline ranks are out of step."
            )
        if self.optimistic is not None:
            self.optimistic.accept(stage, report)
        declined = report.get("declined", ())
        for request_id, (depth, claimed, own_prefix) in report["answers"].items():
            if (
                self._proposed.get(request_id) != depth
                or self._proposed_at.get(request_id) != report["iteration"]
            ):
                continue
            self._answers.setdefault(request_id, {})[stage] = claimed
            if request_id in declined:
                self._declined.add(request_id)
                self.num_declines_received += 1
            if own_prefix is not None and self._rounds.get(request_id, 0) == 0:
                self._follower_prefixes.setdefault(request_id, {})[stage] = own_prefix

    def _propose(self, request_id: int, depth: int) -> None:
        self._proposed[request_id] = depth
        self._proposed_at[request_id] = self.iteration
        self._answers[request_id] = {}
        self._outgoing[request_id] = depth

    def _forget(self, request_id: int) -> None:
        self._proposed.pop(request_id, None)
        self._answers.pop(request_id, None)
        self._confirmed.pop(request_id, None)
        self._first_depth.pop(request_id, None)
        self._follower_prefixes.pop(request_id, None)
        self._rounds.pop(request_id, None)
        self._proposed_at.pop(request_id, None)
        self._started.pop(request_id, None)

    def _drop(self, request_id: int) -> None:
        """Forget a request this rank no longer holds, and tell the followers to
        drop theirs (a proposal for it later in the same message replaces this)."""
        self._forget(request_id)
        self._outgoing[request_id] = None

    def holds(self, request_id: int) -> bool:
        """First rank: whether a reuse depth is proposed or confirmed for a request."""
        return request_id in self._proposed or request_id in self._confirmed

    def drop_held(self, request_ids: Iterable[int]) -> List[int]:
        """First rank, before ``step``: end the agreement of requests held out of it.

        A waiting first chunk that another admission gate holds for several
        iterations (a KV round trip return hold) is left out of ``step``'s
        waiting list. ``step`` would forget its proposal or confirmed depth
        without telling the followers, who would keep their reservations. Each
        held request that is proposed or confirmed is dropped instead: the next
        schedule message carries None for it and every follower releases its
        reservation; it is agreed again from scratch once it is no longer held.

        Returns:
            The request ids dropped; the caller releases this rank's reservation
            of each.
        """
        dropped = [r for r in request_ids if self.holds(r)]
        for request_id in dropped:
            self._drop(request_id)
        self.num_dropped_held += len(dropped)
        return dropped

    def step(
        self,
        waiting_first_chunks: Iterable[Any],
        reserve: Reserve,
        holds_reservation: Callable[[Any], bool],
    ) -> Set[int]:
        """The first rank's agreement step for this iteration, before scheduling.

        Args:
            waiting_first_chunks: the waiting first chunks, oldest first.
            reserve: claims and holds a request's prefix on this rank.
            holds_reservation: whether this rank still holds a request's reservation.

        Returns:
            The request ids to hold out of this iteration's scheduler pass: every
            waiting first chunk whose depth is not confirmed on every stage.
        """
        waiting = {req.py_request_id: req for req in waiting_first_chunks}
        optimistic = self.optimistic
        if optimistic is not None:
            # Optimistic admission: a waiting first chunk the agreement
            # holds nothing for is neither proposed nor held; the scheduler pass
            # admits it at this rank's own claim (pp_stage_agree.py, optimistic admission).
            optimistic.prune(waiting)
            chosen = [r for r in waiting if not self.holds(r) and optimistic.eligible(r)]
            cap = optimistic.max_uncached
            if cap is not None and chosen:
                # Optimistic uncached cap (max_uncached): only a first chunk
                # whose uncached tokens (the memoized SPF probe) are at most the
                # cap goes optimistic; a longer prompt takes the stock agreement,
                # so its later chunks are never held behind an unverified first
                # chunk (``held_started``). Queue state only (no output length).
                kept = [r for r in chosen if self._uncached_tokens(waiting[r]) <= cap]
                optimistic.num_capped += len(chosen) - len(kept)
                chosen = kept
            for request_id in chosen:
                set_reuse_cap(waiting[request_id], None)
                set_reserved_depth(waiting[request_id], None)
            optimistic.begin_step(chosen)
            if chosen:
                waiting = {r: q for r, q in waiting.items() if r not in set(chosen)}
        for request_id in [r for r in (*self._proposed, *self._confirmed) if r not in waiting]:
            # Cancelled or finished while being agreed: the request's normal
            # release frees the reservation on every stage.
            self._forget(request_id)
        if self.spf_order:
            # Not in ``_forget``: a reservation given back is made again later,
            # and keeps its waiting clock and estimate until then.
            for request_id in [r for r in self._first_seen if r not in waiting]:
                del self._first_seen[request_id]
            for request_id in [r for r in self._uncached if r not in waiting]:
                del self._uncached[request_id]
            for request_id in waiting:
                self._first_seen.setdefault(request_id, self.iteration)
        self._tried_alone = {r: None for r in self._tried_alone if r in waiting}
        if self.exhausted and frozenset(waiting) != self._exhausted_waiting:
            self.exhausted = False

        for request_id in list(self._confirmed):
            if not holds_reservation(waiting[request_id]):
                # A failed admission on this rank released the reservation; the
                # next claim may land elsewhere, so agree again (the followers
                # drop theirs unless a new proposal goes out below).
                self._drop(request_id)
                self.num_undone += 1

        for request_id, depth in list(self._proposed.items()):
            answers = self._answers.get(request_id, {})
            if len(answers) < len(self.follower_stages):
                continue
            req = waiting[request_id]
            if any(claimed is None for claimed in answers.values()):
                # A follower could not create the cache this iteration: ask again.
                self.num_retries += 1
                self._propose(request_id, depth)
                continue
            common = min(answers.values())
            if self.diag is not None:
                self.diag.agreement_round(depth, answers)
            if common == depth and holds_reservation(req):
                del self._proposed[request_id]
                self._answers.pop(request_id, None)
                self._confirmed[request_id] = depth
                continue
            # A stage claims less (or this rank lost its reservation): claim at
            # most that here and propose what this rank got, which its own
            # pruning may lower further.
            claimed = reserve(req, min(common, depth))
            if self.diag is not None:
                self.diag.agreement_reclaim(min(common, depth), claimed)
            self._rounds[request_id] = self._rounds.get(request_id, 0) + 1
            if claimed is None:
                self._drop(request_id)
                continue
            self._propose(request_id, claimed)

        # Waiting first chunks oldest first (or shortest-uncached-first, see
        # ``_reservation_order``), the ones refused pages while holding the
        # only reservation last (in the order they were refused).
        self._order = self._reservation_order(waiting)
        if (
            waiting
            and not self._proposed
            and not self._confirmed
            and len(self._tried_alone) == len(waiting)
        ):
            # Every waiting first chunk was refused pages holding the only
            # reservation, with no admission since: start the sweep again.
            self.exhausted = True
            self._exhausted_waiting = frozenset(waiting)
            self.num_sweeps += 1
            self._tried_alone.clear()
        skip_new, self._skip_new = self._skip_new, False
        # SPF order only: the waiting first chunks in arrival order, and how far
        # an arrival-order pass would have got (for the out-of-order count).
        arrival = [r for r in waiting if r not in self._tried_alone] if self.spf_order else []
        fifo = 0
        failed: Set[int] = set()
        for request_id in self._order:
            if skip_new or len(self._proposed) + len(self._confirmed) >= self.budget:
                break
            if request_id in self._proposed or request_id in self._confirmed:
                continue
            req = waiting[request_id]
            claimed = reserve(req, None)
            if claimed is None:
                failed.add(request_id)
                continue
            if self.spf_order:
                # The claim is this rank's reusable prefix now (it may have been
                # evicted since the probe).
                self._uncached[request_id] = max(req.prompt_len - claimed, 1)
                while fifo < len(arrival) and (
                    arrival[fifo] in self._proposed
                    or arrival[fifo] in self._confirmed
                    or arrival[fifo] in failed
                ):
                    fifo += 1
                if fifo < len(arrival) and arrival[fifo] != request_id:
                    self.num_out_of_order += 1
                if self._is_aged(request_id):
                    self.num_aged_reserved += 1
                if self.is_lead_aged(request_id):
                    self.num_lead_reserved += 1
                    jumped = request_id in self._lead_jumps
                    self.num_lead_jumped += jumped
                    if self.diag is not None:
                        self.diag.age_lead_reserved(jumped)
            self._started[request_id] = self._num_started
            self._num_started += 1
            self._first_depth[request_id] = claimed
            self._rounds[request_id] = 0
            self._propose(request_id, claimed)

        for request_id, depth in self._confirmed.items():
            set_reuse_cap(waiting[request_id], depth)
        held = {request_id for request_id in waiting if request_id not in self._confirmed}
        if optimistic is not None:
            # Later chunks of prompts admitted optimistically wait for the verdict.
            held |= optimistic.held_started()
        self.num_held = len(held)
        if self.diag is not None:
            self.diag.agreement_held(len(held))
        return held

    def take_proposals(self) -> Optional[Dict[int, Optional[int]]]:
        """The proposals for this iteration's schedule message, or None when there are none."""
        if not self._outgoing:
            return None
        proposals, self._outgoing = self._outgoing, {}
        return proposals

    def confirmed_depth(self, request_id: int) -> Optional[int]:
        """The depth every stage confirmed for a request, or None."""
        return self._confirmed.get(request_id)

    def check_admitted(
        self, request_id: int, position: int, whole_prompt: bool = True
    ) -> Tuple[bool, Optional[str]]:
        """Account a first chunk the first rank's scheduler pass admitted at ``position``.

        Returns:
            ``(keep, log_line)``. ``keep`` is False when the chunk must leave the
            batch: its position is not the depth every stage confirmed, so the
            followers could not claim it exactly; the caller releases the
            admission and the request is agreed again. ``log_line`` is a line
            for one of the first ``MAX_LOGGED_DISAGREEMENTS`` admitted chunks on
            which the stages disagreed, else None.
        """
        optimistic = self.optimistic
        if (
            optimistic is not None
            and request_id not in self._confirmed
            and optimistic.is_step_optimistic(request_id)
        ):
            # Admitted without an agreement round: resolved by the followers'
            # reports of this iteration (pp_stage_agree.py, optimistic admission).
            optimistic.admitted(request_id, position, self.iteration - 1, whole_prompt)
            self._tried_alone.clear()
            self.exhausted = False
            return True, None
        depth = self._confirmed.get(request_id)
        if depth is None or depth != position:
            self._drop(request_id)
            self.num_undone += 1
            return False, None
        self.num_admitted += 1
        if optimistic is not None:
            optimistic.note_pessimistic_admitted(request_id)
        # The pool changed: every waiting first chunk may be admissible again.
        self._tried_alone.clear()
        self.exhausted = False
        first = self._first_depth.get(request_id, depth)
        prefixes = list(self._follower_prefixes.get(request_id, {}).values())
        if self.diag is not None:
            self.diag.agreement_admitted(
                position, first, self._follower_prefixes.get(request_id, {})
            )
        rounds = self._rounds.get(request_id, 0)
        self._forget(request_id)
        self.num_extra_rounds += rounds
        lowered = position < first
        followers_disagree = bool(prefixes) and max(prefixes) != min(prefixes)
        leader_below = bool(prefixes) and first < min(prefixes)
        if not (lowered or followers_disagree or leader_below):
            return True, None
        self.num_lowered += int(lowered)
        self.max_lowered_by = max(self.max_lowered_by, first - position)
        self.num_followers_disagreed += int(followers_disagree)
        self.num_leader_below += int(leader_below)
        if prefixes:
            self.max_follower_spread = max(self.max_follower_spread, max(prefixes) - min(prefixes))
        if self._num_logged >= MAX_LOGGED_DISAGREEMENTS:
            return True, None
        self._num_logged += 1
        reported = f"{min(prefixes)}..{max(prefixes)}" if prefixes else "unknown"
        return True, (
            f"PP stage agreement: request {request_id} admitted at position "
            f"{position}; the first rank's own prefix was {first}, follower "
            f"stages reported {reported} reusable tokens ({rounds} extra "
            "proposal round(s))."
        )

    def relieve(
        self,
        pressure: bool,
        stalled: bool,
        refused: Set[int],
        others: bool,
        release: Callable[[int], None],
    ) -> List[int]:
        """First rank, after its scheduler pass: give reservations back under page pressure.

        Reserved prefixes pin pages no other request can use (on the last cache
        tier); stock admission would have left them evictable. Under pressure
        the outstanding reservations are halved, the oldest one (in this step's
        order) always kept, the unconfirmed and then the newest given back
        first, and the bound lowered to what is kept; no new reservation is made
        until the bound allows it, and every pass without pressure raises the
        bound by one, up to ``max_reserved``. The one always kept is the first
        reserved request of this step's order: the oldest, or with
        ``TLLM_PP_STAGE_AGREE_SPF_ORDER=1`` the first of
        ``_reservation_order`` (an aged one, else the fewest uncached tokens);
        the others are given back newest-started first either way. When the
        only reservation was
        itself refused pages in a stalled pass, it is given back as well, the
        next step makes no reservation (so one pass runs with none), and the
        request is tried again after every other waiting first chunk -- unless
        it is the only request that could run at all, in which case giving it
        back would change nothing and it stays, as a stock pass would retry it.

        A follower's decline (``answer_proposals``) received since the last call
        counts as pressure too, and the declined reservations are given back
        before the others (the oldest still kept).

        Args:
            pressure: the pass stalled (scheduled nothing while the pool refused
                pages) or preempted or paused a request.
            stalled: the pass scheduled nothing while the pool refused pages.
            refused: waiting first chunks whose confirmed reservation the pass
                refused pages.
            others: requests other than waiting first chunks could have been
                scheduled in the pass (started context requests, generation).
            release: drops the reservation of a request id on this rank.

        Returns:
            The request ids given back; the next schedule message carries None
            for each, and every follower drops its reservation on receipt.
        """
        # A follower declined these for lack of room: its pool is under pressure
        # even when this rank's is not.
        declined = {r for r in self._declined if r in self._proposed or r in self._confirmed}
        self._declined.clear()
        pressure = pressure or bool(declined)
        if not pressure:
            self.budget = min(self.max_reserved, self.budget + 1)
            return []
        self.num_pressure_passes += 1
        reserved = [r for r in self._order if r in self._proposed or r in self._confirmed]
        if not reserved:
            return []
        head = reserved[0]
        if len(reserved) == 1:
            self.budget = 1
            if not (stalled and head in refused) or not (others or len(self._order) > 1):
                return []
            # Even alone this prefix and its chunk do not fit now: try the others.
            self._tried_alone[head] = None
            self.num_refused_alone += 1
            self._skip_new = True
            given_back = [head]
        else:
            self.budget = max(1, len(reserved) // 2)
            rest = sorted(
                reserved[1:],
                key=lambda r: (r not in declined, r in self._confirmed, -self._started.get(r, -1)),
            )
            given_back = rest[: len(reserved) - self.budget]
        for request_id in given_back:
            self._drop(request_id)
            release(request_id)
        self.num_given_back += len(given_back)
        return given_back

    def summary(self) -> str:
        """One line on the first chunks the first rank admitted under the agreement."""
        spf = ""
        if self.spf_order:
            spf = (
                f" Shortest-uncached-first reservations: {self.num_out_of_order} "
                f"made out of arrival order, {self.num_aged_reserved} aged "
                f"(max wait {self.max_wait_iterations} iterations, "
                f"{self.aged_slots} aged slot(s)), {self.num_probes} prefix probe(s)."
            )
            if self.age_lead_iterations > 0:
                spf += (
                    f" Age lead ({self.age_lead_iterations} iterations): "
                    f"{self.num_lead_reserved} reservation(s), {self.num_lead_jumped} "
                    "ahead of the order without it."
                )
        return (
            f"PP stage agreement: {self.num_admitted} first chunk(s) admitted; "
            f"follower stages disagreed on {self.num_followers_disagreed} "
            f"(largest spread {self.max_follower_spread} tokens); the first rank "
            f"reused less than every follower on {self.num_leader_below}; "
            f"admitted below the first rank's own prefix on {self.num_lowered} "
            f"(largest drop {self.max_lowered_by} tokens, {self.num_extra_rounds} "
            f"extra proposal round(s)); {self.num_undone} admission(s) undone; "
            f"{self.num_retries} reservation retry(ies); page pressure on "
            f"{self.num_pressure_passes} pass(es), {self.num_given_back} "
            f"reservation(s) given back, {self.num_refused_alone} refused alone, "
            f"{self.num_sweeps} full sweep(s); {self.num_declines_received} "
            "reservation(s) declined by a follower for lack of room." + spf
        )

    # -------------------------------------------------------------- followers

    def pre_release(
        self,
        proposals: Optional[Mapping[int, Optional[int]]],
        requests_by_id: Mapping[int, Any],
        in_batch: Set[int],
        reserve: Reserve,
        release: Callable[[Any], None],
    ) -> Dict[int, Tuple[int, Optional[int]]]:
        """A follower applies the releasing part of a schedule message before adopting its batch.

        ``TLLM_PP_FOLLOWER_EARLY_RELEASE=1``. The first rank applied these in
        ``step`` (or gave the reservations back after its pass), so it held none
        of the released pages when its pass admitted the batch. For each
        proposal, drops first: a drop (``None``) of a reservation this rank
        holds releases it; a depth below the one this rank holds claims again
        at that depth (``reserve`` drops the deeper hold first), so the agreed
        prefix stays pinned. Anything else -- a new claim, the same or a deeper
        depth -- is left to ``answer_proposals`` after the adoption, as without
        the knob. Every such proposal is for a request outside the message's
        batch: the first rank holds a request out of its pass until it is
        confirmed, and takes one off the confirmed depth out of the batch; a
        request of ``in_batch`` is skipped all the same and counted.

        ``answer_proposals`` of the same message then answers what was applied
        here without claiming it again, so the report is the one it would have
        built alone.

        Args:
            proposals: request id -> proposed depth (None: drop the reservation).
            requests_by_id: this rank's active requests by id.
            in_batch: ids of the context requests of the message's batch.
            reserve: claims and holds a request's prefix on this rank.
            release: drops a request's reservation on this rank.

        Returns:
            request id -> (depth held before, depth claimed now or None) for
            every reservation released or lowered here.
        """
        self._pre_applied = {}
        applied: Dict[int, Tuple[int, Optional[int]]] = {}
        items = sorted((proposals or {}).items(), key=lambda item: item[1] is not None)
        for request_id, depth in items:
            req = requests_by_id.get(request_id)
            if req is None or not is_waiting_first_chunk(req):
                continue
            held = getattr(req, RESERVED_DEPTH_ATTR, None)
            if held is None or (depth is not None and depth >= held):
                continue
            if request_id in in_batch:
                self.num_early_skipped_in_batch += 1
                continue
            if depth is None:
                release(req)
                self._pre_applied[request_id] = None
                self.num_early_releases += 1
                applied[request_id] = (held, None)
                continue
            claimed = reserve(req, depth)
            self._pre_applied[request_id] = claimed
            self.num_early_lowerings += 1
            self.max_early_lowered_by = max(self.max_early_lowered_by, held - depth)
            applied[request_id] = (held, claimed)
        return applied

    def follower_summary(self) -> str:
        """One line on what this follower applied before adopting the batch."""
        return (
            f"PP stage agreement (follower): {self.num_early_releases} early "
            f"release(s), {self.num_early_lowerings} early lowering(s) (largest "
            f"lowered by {self.max_early_lowered_by} tokens) before adoption; "
            f"{self.num_early_skipped_in_batch} in-batch skip(s)."
        )

    def answer_proposals(
        self,
        proposals: Optional[Mapping[int, Optional[int]]],
        requests_by_id: Mapping[int, Any],
        reserve: Reserve,
        release: Callable[[Any], None],
        probe: Callable[[Any], Optional[int]],
        has_room: Optional[Callable[[Any], bool]] = None,
    ) -> None:
        """A follower claims each proposed depth and records its answer.

        Drops (``None``) are applied first, so a reservation the first rank gave
        back no longer counts against the room of the ones it proposes. A
        reservation made while this rank already holds another one is kept only
        if ``has_room`` says the pools still have room for the request's first
        chunk; otherwise it is released at once and answered as claimed
        nothing (declined; the report lists it). The first rank cannot confirm
        a depth without this rank's claim, so a declined request is never
        admitted on the strength of a reservation this rank released.

        Args:
            proposals: request id -> proposed depth (None: drop the reservation).
            requests_by_id: this rank's active requests by id.
            reserve: claims and holds a request's prefix on this rank.
            release: drops a request's reservation on this rank.
            probe: this stage's own uncapped reusable prefix of a request.
            has_room: whether the pools still have room for a request's first
                chunk with every reservation held (None: never decline).

        Proposals ``pre_release`` already applied for this message are not
        claimed again: a drop is skipped, a lowered depth answers the depth
        claimed then (claimed once more if that claim failed, the one attempt
        an answer makes without the knob).
        """
        pre, self._pre_applied = self._pre_applied, {}
        items = sorted((proposals or {}).items(), key=lambda item: item[1] is not None)
        held = {
            request_id
            for request_id, req in requests_by_id.items()
            if getattr(req, RESERVED_DEPTH_ATTR, None) is not None
        }
        for request_id, depth in items:
            req = requests_by_id.get(request_id)
            if req is None or not is_waiting_first_chunk(req):
                if depth is not None:
                    self._answers_out[request_id] = (depth, None, None)
                continue
            held.discard(request_id)
            if depth is None:
                if request_id not in pre:
                    release(req)
                continue
            own_prefix = probe(req)
            claimed = pre.get(request_id) if request_id in pre else None
            if claimed is None:
                claimed = reserve(req, depth)
            if claimed is not None and held and has_room is not None and not has_room(req):
                # Another reservation already pins pages here and this one would
                # leave too little room for a chunk: decline it.
                release(req)
                claimed = None
                self._declined_out.append(request_id)
                self.num_declined += 1
            if claimed is not None:
                held.add(request_id)
            self._answers_out[request_id] = (depth, claimed, own_prefix)

    def build_report(self) -> Dict[str, Any]:
        """This follower's report for the current iteration: its answers, and the
        reservations among them it declined for lack of room."""
        answers, self._answers_out = self._answers_out, {}
        report = {"iteration": self.iteration, "answers": answers}
        if self._declined_out:
            report["declined"], self._declined_out = self._declined_out, []
        if self._poisoned_out:
            report["poisoned"], self._poisoned_out = self._poisoned_out, []
        return report

    def add_poisoned(self, request_id: int) -> None:
        """Follower, optimistic admission: this iteration's report lists
        ``request_id`` as run over pages this stage could not claim."""
        self._poisoned_out.append(request_id)

    def advance(self) -> None:
        """End this rank's agreement step for the current iteration."""
        self.iteration += 1


# ---------------------------------------------------------------------------
# Opt-in: early acceptance of the followers' reuse answers.
#
# The first rank reads the followers' reuse answers as soon as they arrive (opt-in).
#
# Under ``TLLM_PP_STAGE_AGREE=1`` (``pp_stage_agree.py``) every follower sends one
# report per PP loop iteration once it adopted that iteration's schedule, and the
# first rank receives it ``lag`` iterations later (``probe_lag``: ring depth - 1),
# where the blocking receive is known not to wait. A new request's first chunk is
# held out of the first rank's scheduler pass until every stage confirmed its
# reuse depth, so it waits at least ``lag`` iterations even when every follower
# answered much earlier.
#
# ``TLLM_PP_STAGE_AGREE_EARLY_ACCEPT=1`` makes the first rank, at the top of each
# iteration, receive every report that has already arrived (``MPI_Iprobe`` per
# follower, then a receive that cannot block) and hand its reuse answers to the
# agreement at once. Nothing else moves:
#
# * The followers are unchanged: they claim, answer and send exactly as before.
# * Each report is still *consumed* at its due iteration: the iteration-order check
#   and the admission back-pressure snapshot (``pp_admission.py``) are applied
#   there, from the buffer, exactly as the blocking receive applied them.
# * MPI does not reorder messages of one (source, tag) pair, so a stage's reports
#   are buffered in iteration order and the due report is the oldest buffered one;
#   when it has not arrived yet the stock blocking receive takes it.
# * An answer counts only if it answers the proposal currently out for its request
#   (``PPStageAgreement.accept``), so reading it earlier never confirms a stale
#   proposal. A follower that answered holds its reservation (program order: the
#   claim precedes its adoption of any later batch), so a chunk the first rank
#   admits on an early answer is adopted from that reservation, at the same depth
#   as with the stock lag.
# * The first rank never waits longer than before: probes do not block, and the
#   only blocking receive is the stock one at the stock iteration.
#
# ``TLLM_PP_STAGE_AGREE_EARLY_ACCEPT=file:<path>`` turns early reads on while
# ``<path>`` exists (checked every ``CONTROL_PERIOD`` iterations), for same-server
# A/B runs; switching is safe at any iteration (buffered reports not yet accepted
# are accepted at their due iteration, as without the knob).
#
# How early an answer can arrive depends on how far each follower's host runs
# behind the first rank; ``TLLM_PP_FOLLOWER_ASYNC_DEPTH`` (``pp_async_depth.py``)
# lets the followers' hosts run ahead of their devices.
#
# Unset, nothing here runs and the PP loop is unchanged.

import time as _time

PP_STAGE_AGREE_EARLY_ACCEPT_ENV = "TLLM_PP_STAGE_AGREE_EARLY_ACCEPT"
# Every this many iterations the first rank logs one cumulative line
# ("PP agree early: ...") and, in file mode, checks the control file.
CONTROL_PERIOD = 32
LOG_PERIOD_S = 5.0
# Histogram bins (iterations): arrival lag of a report, hold of a first chunk.
LAG_BINS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 16)
HOLD_BINS = (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 64)


def early_accept_setting(environ: Optional[Mapping[str, str]] = None) -> Tuple[bool, Optional[str]]:
    """``(requested, control_path)`` for ``TLLM_PP_STAGE_AGREE_EARLY_ACCEPT``.

    ``1``: always on (path None); ``file:<path>``: on while the file exists;
    unset / ``0``: off.

    Raises:
        ValueError: any other value.
    """
    environ = os.environ if environ is None else environ
    raw = environ.get(PP_STAGE_AGREE_EARLY_ACCEPT_ENV, "").strip()
    if raw in ("", "0"):
        return False, None
    if raw == "1":
        return True, None
    if raw.startswith("file:") and len(raw) > 5:
        return True, raw[5:]
    raise ValueError(f"{PP_STAGE_AGREE_EARLY_ACCEPT_ENV}={raw!r}: expected 0, 1 or file:<path>")


def _bin(value: int, bins: Tuple[int, ...]) -> int:
    index = 0
    for i, edge in enumerate(bins):
        if value >= edge:
            index = i
    return index


class EarlyReports:
    """First rank: buffered follower reports and the early acceptance of their answers.

    Args:
        stages: the follower stages (the ranks the reports come from).
        probe: ``probe(stage) -> bool``, whether a report from ``stage`` has arrived.
        recv: ``recv(stage) -> report``, the (blocking) receive of the next one.
        control_path: file mode (on while it exists), or None (always on).
        clock: wall clock for the periodic log (seconds).
    """

    def __init__(
        self,
        stages: List[int],
        probe: Callable[[int], bool],
        recv: Callable[[int], Mapping[str, Any]],
        control_path: Optional[str] = None,
        clock: Callable[[], float] = _time.time,
    ):
        self.stages = list(stages)
        self._probe = probe
        self._recv = recv
        self.control_path = control_path
        self._clock = clock
        self.on = control_path is None or os.path.exists(control_path)
        # stage -> deque of [report, accepted]
        self._buffer: Dict[int, Deque[List[Any]]] = {s: deque() for s in self.stages}
        self._last_iteration: Dict[int, int] = {s: -1 for s in self.stages}
        self._iterations = 0
        self._last_log = clock()
        # Counters (cumulative; the log line prints them).
        self.lag_hist: Dict[int, List[int]] = {s: [0] * len(LAG_BINS) for s in self.stages}
        self.early_accepted = 0
        self.due_accepted = 0
        self.blocking_recvs = 0
        self.toggles = 0
        # First-chunk hold accounting: request id -> first iteration seen waiting.
        self._first_seen: Dict[int, int] = {}
        self.hold_hist = [0] * len(HOLD_BINS)
        self.hold_sum = 0
        self.admitted = 0
        # Fill accounting of scheduled batches while first chunks waited.
        self.queued_iters = 0
        self.queued_empty_iters = 0
        self.queued_tokens = 0
        self.queued_budget = 0
        self.all_iters = 0
        self.all_tokens = 0

    # ------------------------------------------------------------ reports
    def poll(self, iteration: int, accept: Callable[[int, Mapping[str, Any], int], None]) -> None:
        """Top of the first rank's iteration ``iteration``: buffer every arrived report and,
        when on, accept the answers of each (``accept(stage, report, report_iteration)``)."""
        self._iterations += 1
        if self.control_path is not None and self._iterations % CONTROL_PERIOD == 0:
            on = os.path.exists(self.control_path)
            if on != self.on:
                self.on = on
                self.toggles += 1
        if not self.on:
            return
        for stage in self.stages:
            buf = self._buffer[stage]
            while self._probe(stage):
                report = self._recv(stage)
                self._check_order(stage, report)
                self.lag_hist[stage][_bin(iteration - report["iteration"], LAG_BINS)] += 1
                buf.append([report, False])
            for item in buf:
                if not item[1]:
                    accept(stage, item[0], item[0]["iteration"])
                    item[1] = True
                    self.early_accepted += 1

    def _check_order(self, stage: int, report: Mapping[str, Any]) -> None:
        it = report["iteration"]
        if it <= self._last_iteration[stage]:
            raise RuntimeError(
                f"PP stage {stage} report of iteration {it} arrived after iteration "
                f"{self._last_iteration[stage]}; MPI order broken"
            )
        self._last_iteration[stage] = it

    def take_due(self, stage: int, due: int) -> Tuple[Mapping[str, Any], bool]:
        """The report of ``stage`` due at iteration ``due`` (buffered, else a blocking receive),
        and whether its answers were already accepted."""
        buf = self._buffer[stage]
        if buf:
            report, accepted = buf.popleft()
        else:
            report = self._recv(stage)
            self._check_order(stage, report)
            accepted = False
            self.blocking_recvs += 1
        if report["iteration"] != due:
            raise RuntimeError(
                f"PP stage {stage} sent its reuse report of iteration {report['iteration']}, "
                f"but the first rank expected iteration {due}; the pipeline ranks are out of step."
            )
        if not accepted:
            self.due_accepted += 1
        return report, accepted

    # ------------------------------------------------------------ holds / fill
    def note_waiting(self, iteration: int, waiting_ids) -> None:
        """Record the first iteration each waiting first chunk was seen (before the step)."""
        live = set()
        for request_id in waiting_ids:
            live.add(request_id)
            self._first_seen.setdefault(request_id, iteration)
        for request_id in [r for r in self._first_seen if r not in live]:
            del self._first_seen[request_id]

    def note_admitted(self, iteration: int, request_id: int) -> None:
        start = self._first_seen.pop(request_id, None)
        if start is None:
            return
        hold = iteration - start
        self.hold_hist[_bin(hold, HOLD_BINS)] += 1
        self.hold_sum += hold
        self.admitted += 1

    def note_batch(self, tokens: int, budget: int, queued: bool) -> None:
        """One scheduler pass: tokens scheduled, the token budget, and whether first
        chunks were waiting (held) after the pass."""
        self.all_iters += 1
        self.all_tokens += tokens
        if queued:
            self.queued_iters += 1
            self.queued_tokens += tokens
            self.queued_budget += budget
            if tokens == 0:
                self.queued_empty_iters += 1

    # ------------------------------------------------------------ log
    def maybe_log(self, log: Callable[[str], None], final: bool = False) -> None:
        now = self._clock()
        if not final and now - self._last_log < LOG_PERIOD_S:
            return
        self._last_log = now
        lags = " ".join(f"s{s}:" + ",".join(str(c) for c in self.lag_hist[s]) for s in self.stages)
        log(
            f"PP agree early: t={now:.3f} on={int(self.on)} toggles={self.toggles} "
            f"iters={self._iterations} early_acc={self.early_accepted} due_acc={self.due_accepted} "
            f"blocking={self.blocking_recvs} admitted={self.admitted} hold_sum={self.hold_sum} "
            f"hold_hist={','.join(str(c) for c in self.hold_hist)} lag_hist[{lags}] "
            f"q_iters={self.queued_iters} q_empty={self.queued_empty_iters} "
            f"q_tok={self.queued_tokens} q_budget={self.queued_budget} "
            f"all_iters={self.all_iters} all_tok={self.all_tokens}" + (" final" if final else "")
        )

    def drain(self, stage: int) -> Optional[Tuple[Mapping[str, Any], bool]]:
        """Shutdown: the oldest buffered report of ``stage`` (and whether accepted), or None."""
        buf = self._buffer[stage]
        if not buf:
            return None
        report, accepted = buf.popleft()
        return report, accepted


# ---------------------------------------------------------------------------
# Opt-in: optimistic admission of first context chunks.
#
# Optimistic admission of first context chunks under the PP stage agreement (not
# enabled in this build: PyExecutor._create_pp_optimistic returns None).
#
# Under ``TLLM_PP_STAGE_AGREE=1`` (``pp_stage_agree.py``) the first rank holds a
# new prompt's first chunk out of its scheduler pass until every follower stage
# has confirmed that it can claim the same reused prefix. The confirmation is a
# round trip through the followers' reports: the first chunk waits until the last
# stage's host has adopted the iteration that carried the proposal, several
# iterations of the PP ring, although the followers almost always confirm the
# depth the first rank proposed.
#
# Optimistic admission admits a first chunk without that round:
#
# * **First rank.** A waiting first chunk that the agreement holds nothing for
#   is not proposed and not held; its scheduler pass admits it at the first
#   rank's own claim. The schedule message names every first chunk admitted this
#   way (``PP_OPT_MESSAGE_ATTR``).
# * **Followers.** A follower claims the prefix of such a chunk when it adopts
#   the batch, capped at the first rank's position
#   (``KVCacheV2Scheduler.adopt_first_context_chunk(optimistic=True)``). When the
#   claim reaches the position, nothing else differs from an agreed chunk. When it
#   falls short (a sliding-window stage whose interior window pages are gone), the
#   follower still runs the chunk at the first rank's position -- every stage
#   must run the same batch -- over freshly allocated pages for the tokens it
#   could not claim, and marks the request *poisoned*: its own KV, and that of
#   every later stage, is not the prompt's KV. The follower's report of that
#   iteration lists it.
# * **Verdict.** The first rank receives every follower's report of iteration
#   ``j`` at the top of iteration ``j + lag`` at the latest (``probe_lag``), the
#   iteration in which every rank handles micro-batch ``j`` (synchronous relay).
#   Once it holds every report of ``j`` it resolves each first chunk admitted
#   optimistically in ``j``: poisoned if any follower listed it. The verdicts ride
#   the next schedule message, which every follower adopts before it handles
#   ``j``.
# * **Abort.** At its handle of the micro-batch, every rank takes a poisoned
#   request out of the batch before anything reads it -- the sampler skips it, no
#   token, response or KV hand-off follows, and its blocks are never committed for
#   reuse -- and restarts it from its first chunk (``PyExecutor._pp_opt_restart``).
#   The restarted request is agreed by the stock protocol (it never goes
#   optimistic again), so it runs at a depth every stage can claim exactly.
# * **Early KV sends.** With ``TLLM_PP_EARLY_KV_SEND=1`` a follower publishes a
#   request's KV when its own forward finished, before any verdict. Stages after a
#   poisoned one computed from wrong hidden states without knowing it, so each
#   follower forwards the poisoned requests of an iteration to the next stage
#   right after its adoption (``STAGE_OPT_POISON``, one small message per
#   iteration that admitted a first chunk optimistically); a stage never publishes
#   or commits a request it knows to be poisoned. A stage before the poisoned one
#   holds correct KV; its early send is cancelled at the abort.
# * **Later chunks.** A prompt whose first chunk did not cover the whole prompt
#   is held out of the first rank's pass from its second chunk on until its
#   verdict, so an abort only ever discards the micro-batch of its first chunk.
#
# Every token emitted and every block committed therefore comes from a chunk that
# every stage ran at a depth it claimed exactly; an aborted chunk only costs the
# compute it took. A control path turns new optimistic admissions on while it
# exists (checked every ``CONTROL_PERIOD`` iterations); switching is safe at
# any iteration (admissions already made are resolved as above, and requests
# already in the agreement stay in it).
#
# Off, nothing here runs and the PP loop is unchanged.


# Instance attribute of the schedule message (SerializableSchedulerOutput):
# {"chunks": {request id: position}, "verdicts": {request id: poisoned}}.
PP_OPT_MESSAGE_ATTR = "pp_optimistic"
# Key of a follower report: the request ids this follower poisoned in the
# iteration the report answers.
POISONED_REPORT_KEY = "poisoned"
# Attribute set on a request a stage ran over pages it could not claim.
POISONED_ATTR = "py_pp_opt_poisoned"


def is_poisoned(req: Any) -> bool:
    """Whether this stage ran ``req``'s first chunk over pages it could not claim."""
    return bool(getattr(req, POISONED_ATTR, False))


def set_poisoned(req: Any, poisoned: bool) -> None:
    setattr(req, POISONED_ATTR, poisoned)


class PPOptimisticAdmission:
    """One rank's state of the optimistic first-chunk admission.

    First rank: ``control`` once per iteration; ``eligible`` / ``begin_step``
    from ``PPStageAgreement.step``; ``admitted`` from
    ``PPStageAgreement.check_admitted``; ``accept`` for every follower report;
    ``take_message`` into the schedule message; ``held_started`` for the pass.
    Every rank: ``on_message`` with the schedule message; ``take_abort`` /
    ``unverified`` at the handle of a micro-batch.

    Args:
        pp_rank: this rank's pipeline stage.
        follower_stages: the follower stages (first rank only reads them).
        control_path: file mode (on while it exists), or None (always on).
        clock: wall clock for the periodic log (seconds).
    """

    def __init__(
        self,
        pp_rank: int,
        follower_stages: Iterable[int],
        control_path: Optional[str] = None,
        clock: Callable[[], float] = _time.time,
    ):
        self.pp_rank = pp_rank
        self.stages = list(follower_stages)
        self.control_path = control_path
        self._clock = clock
        self.on = control_path is None or os.path.exists(control_path)
        self._iterations = 0
        self._last_log = clock()
        # First rank: per iteration, the first chunks admitted optimistically
        # (request id -> (position, covers the whole prompt)), the follower
        # stages whose report of it was accepted, and the poisoned ids listed.
        self._pending: Dict[int, Dict[int, Tuple[int, bool]]] = {}
        self._seen: Dict[int, Set[int]] = {}
        self._poison: Dict[int, Set[int]] = {}
        # First rank: prompts admitted optimistically whose first chunk did not
        # cover the prompt, held until their verdict; verdicts for the next
        # message; requests that take the stock agreement from now on; this
        # step's optimistic first chunks.
        self._held_started: Dict[int, int] = {}
        self._verdicts_out: Dict[int, bool] = {}
        self._chunks_out: Dict[int, int] = {}
        self._pessimistic: Set[int] = set()
        self._step_ids: Set[int] = set()
        # Every rank: optimistic first chunks without a verdict yet (request id
        # -> iteration seen), and the poisoned ones to abort at their handle.
        self.unverified: Dict[int, int] = {}
        self.abort: Set[int] = set()
        # Counters.
        self.num_admitted = 0
        self.num_admitted_partial = 0
        self.num_verified = 0
        self.num_poisoned = 0
        self.num_aborted = 0
        self.num_aborted_cancelled = 0
        self.num_held_started_iters = 0
        self.num_poisoned_here = 0
        self.num_chain_msgs = 0
        self.chain_wait_s = 0.0
        self.toggles = 0
        self.num_pessimistic_admitted = 0
        # First rank, optimistic uncached cap: the uncached
        # token cap of an optimistic first chunk (None: no cap) and how many
        # eligible first chunks it sent to the stock agreement.
        self.max_uncached: Optional[int] = None
        self.num_capped = 0

    # ------------------------------------------------------------ first rank
    def control(self) -> None:
        """Top of the first rank's iteration: re-read the control file every ``CONTROL_PERIOD``."""
        self._iterations += 1
        if self.control_path is not None and self._iterations % CONTROL_PERIOD == 0:
            on = os.path.exists(self.control_path)
            if on != self.on:
                self.on = on
                self.toggles += 1

    def eligible(self, request_id: int) -> bool:
        """Whether a waiting first chunk the agreement holds nothing for goes optimistic now."""
        return self.on and request_id not in self._pessimistic

    def prune(self, waiting_ids: Iterable[int]) -> None:
        """Forget the pessimistic marks of requests no longer waiting (admitted, cancelled)."""
        live = set(waiting_ids)
        self._pessimistic &= live

    def begin_step(self, request_ids: Iterable[int]) -> None:
        self._step_ids = set(request_ids)

    def is_step_optimistic(self, request_id: int) -> bool:
        return request_id in self._step_ids

    def admitted(self, request_id: int, position: int, iteration: int, whole_prompt: bool) -> None:
        """The first rank's pass of ``iteration`` admitted an optimistic first chunk at ``position``."""
        self._step_ids.discard(request_id)
        self._pending.setdefault(iteration, {})[request_id] = (position, whole_prompt)
        self._chunks_out[request_id] = position
        self.unverified[request_id] = iteration
        self.num_admitted += 1
        if not whole_prompt:
            self._held_started[request_id] = iteration
            self.num_admitted_partial += 1

    def accept(self, stage: int, report: Mapping[str, Any]) -> None:
        """A follower report, accepted once (early or at its due iteration)."""
        iteration = report["iteration"]
        if iteration not in self._pending:
            if report.get(POISONED_REPORT_KEY):
                raise RuntimeError(
                    f"PP stage {stage} reported poisoned requests "
                    f"{report[POISONED_REPORT_KEY]} for iteration {iteration}, in which "
                    "the first rank admitted no first chunk optimistically."
                )
            return
        poisoned = set(report.get(POISONED_REPORT_KEY, ()))
        unknown = poisoned - set(self._pending[iteration])
        if unknown:
            raise RuntimeError(
                f"PP stage {stage} reported requests {sorted(unknown)} poisoned in iteration "
                f"{iteration}, which the first rank did not admit optimistically there."
            )
        self._poison.setdefault(iteration, set()).update(poisoned)
        seen = self._seen.setdefault(iteration, set())
        seen.add(stage)
        if len(seen) < len(self.stages):
            return
        bad = self._poison.pop(iteration, set())
        del self._seen[iteration]
        for request_id in self._pending.pop(iteration):
            poisoned_here = request_id in bad
            self._verdicts_out[request_id] = poisoned_here
            if not poisoned_here:
                # A poisoned one stays held until its restart (mark_pessimistic):
                # its abort runs at its handle, which may be iterations later.
                self._held_started.pop(request_id, None)
            self._resolve(request_id, poisoned_here)
            if poisoned_here:
                self.num_poisoned += 1
            else:
                self.num_verified += 1

    def held_started(self) -> Set[int]:
        """Prompts whose later chunks wait for the verdict of their optimistic first chunk."""
        self.num_held_started_iters += len(self._held_started)
        return set(self._held_started)

    def take_message(self) -> Optional[Dict[str, Dict[int, Any]]]:
        """The optimistic fields of this iteration's schedule message, or None."""
        if not self._chunks_out and not self._verdicts_out:
            return None
        message = {"chunks": self._chunks_out, "verdicts": self._verdicts_out}
        self._chunks_out, self._verdicts_out = {}, {}
        return message

    def mark_pessimistic(self, request_id: int) -> None:
        """A restarted request: its next first chunk goes through the stock agreement."""
        self._held_started.pop(request_id, None)
        self._pessimistic.add(request_id)

    def release_held(self, request_id: int) -> None:
        """An aborted request left to its cancellation: stop holding it."""
        self._held_started.pop(request_id, None)

    def note_pessimistic_admitted(self, request_id: int) -> None:
        if request_id in self._pessimistic:
            self.num_pessimistic_admitted += 1

    # ------------------------------------------------------------ every rank
    def _resolve(self, request_id: int, poisoned: bool) -> None:
        self.unverified.pop(request_id, None)
        if poisoned:
            self.abort.add(request_id)

    def on_message(
        self, message: Optional[Mapping[str, Mapping[int, Any]]], iteration: int
    ) -> None:
        """A follower adopts a schedule message's optimistic fields (the first rank applied its own)."""
        if not message:
            return
        for request_id in message.get("chunks", {}):
            self.unverified[request_id] = iteration
        for request_id, poisoned in message.get("verdicts", {}).items():
            self._resolve(request_id, bool(poisoned))

    def take_abort(self, request_id: int) -> bool:
        """At a handle: whether ``request_id`` is aborted (consumes the mark)."""
        if request_id in self.abort:
            self.abort.discard(request_id)
            return True
        return False

    # ------------------------------------------------------------ log
    def summary(self) -> str:
        return (
            f"PP agree optimistic: stage={self.pp_rank} on={int(self.on)} toggles={self.toggles} "
            f"admitted={self.num_admitted} partial={self.num_admitted_partial} "
            f"verified={self.num_verified} poisoned={self.num_poisoned} "
            f"aborted={self.num_aborted} aborted_cancelled={self.num_aborted_cancelled} "
            f"pessimistic_admitted={self.num_pessimistic_admitted} "
            f"held_started_iters={self.num_held_started_iters} "
            f"capped={self.num_capped} "
            f"unverified={len(self.unverified)} poisoned_here={self.num_poisoned_here} "
            f"chain_msgs={self.num_chain_msgs} chain_wait_ms={self.chain_wait_s * 1e3:.1f}"
        )

    def maybe_log(self, log: Callable[[str], None], final: bool = False) -> None:
        now = self._clock()
        if not final and now - self._last_log < LOG_PERIOD_S:
            return
        self._last_log = now
        log(self.summary() + (" final" if final else ""))

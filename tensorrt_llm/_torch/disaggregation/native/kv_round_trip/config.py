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
"""KV round trip configuration: two environment variables; every other setting is a constant.

KV round trip reads exactly two variables:

- ``TRTLLM_KV_ROUND_TRIP``: ``0`` / ``1`` (unset or empty is 0). Anything else raises ``ValueError`` at executor
  start. With it off nothing else is read.
- ``TRTLLM_KV_ROUND_TRIP_VERIFY``: ``off`` / ``sample`` / ``all``, with the aliases ``0`` = off and ``1`` = sample
  (unset or empty is off). A debug content check of the returns (``return_path_verify``): ``sample`` hashes
  ``VERIFY_SAMPLE_BLOCKS`` blocks of every return, ``all`` every block. Anything else raises at start.

With ``TRTLLM_KV_ROUND_TRIP=1``, any other non-empty ``TRTLLM_KV_ROUND_TRIP_*`` variable raises at start as well: a
configuration that still sets one would otherwise run without the setting it means.

Every other setting is a ``KvRoundTripConfig`` field whose default is the value KV round trip is tuned for.
Tests build variants with ``dataclasses.replace``; nothing reads those fields from the environment. The return
holds count executor iterations, not milliseconds: on a tensor-parallel context server every rank evaluates
them in the same iteration, so a wall-clock bound would let ranks schedule differently.
"""

import dataclasses
import os
from typing import Mapping, Optional, Sequence, Tuple

ENV = "TRTLLM_KV_ROUND_TRIP"
VERIFY_ENV = "TRTLLM_KV_ROUND_TRIP_VERIFY"
# The only KV round trip variables; any other non-empty name with the ``TRTLLM_KV_ROUND_TRIP_`` prefix raises when KV
# round trip is on.
ENV_NAMES = (ENV, VERIFY_ENV)
_ENV_PREFIX = ENV + "_"

# ``TRTLLM_KV_ROUND_TRIP_VERIFY`` modes, and the numeric aliases (0 = off, 1 = sample).
VERIFY_MODES = ("off", "sample", "all")
_VERIFY_ALIASES = {"0": "off", "1": "sample"}
# Blocks per return the ``sample`` mode hashes; ``all`` hashes every block.
VERIFY_SAMPLE_BLOCKS = 4

# The return paths this build registers (``transport_<name>``); tests also build cores on ``loopback``.
RETURN_PATHS = ("return_path",)

# Part of a generation deadline a READY announces that a context rank leaves for the copy and the answer: a
# return waiting for a destination (``dest_wait_ms``) stops waiting this long before the deadline.
DEST_WAIT_COPY_MARGIN_MS = 500

# Parts of ``keep_away_tail``: ``idle_drop`` re-attaches the idle child-chain demotion to a landed chain, ``touch``
# ages a chain from the first rank's land on every pipeline stage.
KEEP_AWAY_TAIL_PARTS = ("idle_drop", "touch")

# Largest share of this rank's full-attention GPU pool that the KV round trip budgets (reserve, worker allocation and
# pipeline follower GPU budget, together) may take as admission room. The budgets are fixed sizes
# (``reserve_mb`` and the others); on a pool smaller than 8x their sum they shrink in proportion, so a small
# pool keeps most of its room. A full-attention GPU pool of 375,040 slots of 256 KiB (91.6 GiB, a PP4 context
# stage of a large model) gets 11.4 GiB at this share, more than the 10 GiB the budgets sum to, so they are
# unchanged there.
BUDGET_POOL_FRACTION = 0.125


def round_trip_enabled(env: Optional[Mapping[str, str]] = None) -> bool:
    """Whether ``TRTLLM_KV_ROUND_TRIP=1``. Unset or empty is off.

    Raises:
        ValueError: the value is neither 0 nor 1.
    """
    env = os.environ if env is None else env
    raw = env.get(ENV)
    value = (raw or "").strip()
    if value not in ("", "0", "1"):
        raise ValueError(f"{ENV}={raw!r}: expected 0 or 1")
    return value == "1"


def verify_mode(env: Optional[Mapping[str, str]] = None) -> str:
    """``TRTLLM_KV_ROUND_TRIP_VERIFY`` as one of ``VERIFY_MODES``.

    Raises:
        ValueError: the value is neither a mode nor an alias.
    """
    env = os.environ if env is None else env
    raw = env.get(VERIFY_ENV)
    value = (raw or "").strip().lower()
    if value == "":
        return "off"
    value = _VERIFY_ALIASES.get(value, value)
    if value not in VERIFY_MODES:
        raise ValueError(
            f"{VERIFY_ENV}={raw!r}: expected one of {', '.join(VERIFY_MODES)} (or 0 / 1)"
        )
    return value


def unknown_variables(env: Optional[Mapping[str, str]] = None) -> Sequence[str]:
    """The non-empty ``TRTLLM_KV_ROUND_TRIP_*`` variables that are not KV round trip variables, sorted."""
    env = os.environ if env is None else env
    return sorted(
        k
        for k, v in env.items()
        if k.startswith(_ENV_PREFIX) and k not in ENV_NAMES and (v or "").strip() != ""
    )


@dataclasses.dataclass(frozen=True)
class KvRoundTripConfig:
    """KV round trip settings. ``verify`` comes from ``TRTLLM_KV_ROUND_TRIP_VERIFY``; every other field is a constant
    whose default is the tuned value (tests change them with ``dataclasses.replace``)."""

    # The return transport; both roles must use the same one.
    return_path: str = "return_path"
    # Target size of the return slot reserve per context rank. The reserve fills from freed slots; nothing is
    # allocated at start-up (``budget_slots`` caps it on a small pool).
    reserve_mb: int = 2048
    # Released GPU slots refill the reserve.
    reserve_feed: bool = True
    # GPU memory a pipeline follower may allocate for a return outside the reserve, charged to its admission
    # snapshot; beyond it a follower drops the return (no destination).
    follower_gpu_mb: int = 0
    # On a context server without tensor parallelism (each rank schedules on its own state), a transport thread
    # allocates a return destination the reserve cannot give (the whole destination, not the reserve's
    # shortfall), under the KV cache manager lock, instead of waiting for the next executor iteration.
    worker_alloc: bool = True
    # GPU memory per rank those allocations may hold at once; its unused part is charged to the admission room
    # like the reserve deficit, so a scheduled allocation never finds it gone.
    worker_alloc_mb: int = 8192
    # A return that the executor's rung of the destination ladder cannot serve waits for a destination instead
    # of being dropped: the record stays in the wait set, and every executor iteration tries the reserve, the
    # worker-allocation budget and the GPU rung again, until this many ms after the first READY; then it is
    # dropped (``no_dest``). A waiting return holds no destination (every allocation is all or nothing), so it
    # takes nothing from another return, and the writers stay unanswered meanwhile (the generation side keeps
    # its pages). On the first rank of a pipeline a land whose followers have not all reported also waits this
    # long plus 500 ms after the copy completed. It stays below ``gen_deadline_ms`` minus the copy time: a READY
    # announces that deadline, and the wait of its return also ends DEST_WAIT_COPY_MARGIN_MS before it. 0 = off.
    # Not used on a tensor-parallel context core (ranks would decide on different clocks).
    dest_wait_ms: int = 1500
    # The GPU rung of the first rank of a pipeline (or of a rank without one) asks for free or evictable slots
    # of the full-attention pool group only, less the admission room the KV round trip budgets hold, instead of for a
    # whole context chunk's room in every pool group: a return takes full-attention slots only.
    fa_room_rung: bool = True
    # The first rank of a pipeline drops (``group_dropped``) instead of landing a return that some follower
    # dropped, so that no stage keeps a copy the stages cannot reuse together.
    group_drop: bool = True
    # Which ranks keep a chain whose return could exceed the largest destination the rank can get without the
    # executor's GPU rung (the reserve target, the worker-allocation budget and, on a pipeline follower, its
    # GPU return budget): 0 none, 1 pipeline followers, 2 every rank. A kept chain is counted as
    # cancelled_too_big; on the first rank of a pipeline the followers keep theirs too.
    release_cap: int = 2
    # Depth gain in tokens at which a request whose match runs into a returning chain waits for that return
    # even when it is not the chain's next turn.
    return_hold_gain_tokens: int = 4096
    # Iterations a request is held while its chain is returning.
    hold_iters: int = 16
    # The admission probes only the first this many waiting requests that are not held (a request further back
    # is probed when it reaches the head); 0 probes every waiting request.
    probe_head: int = 16
    # The admission skips, without a probe, a waiting request whose conversation family has no live record on
    # this rank (it cannot meet an away block of its own family); a request without a family, or a pass with a
    # live record without one, is probed with the prefilter off. A ``probe_budget_us`` > 0 turns it on as well
    # (TP 1 only), which the defaults do.
    probe_prefilter: bool = False
    # Host time one admission pass may spend probing; it turns the family prefilter on and bounds only the
    # requests the prefilter lets through. Once spent (after at least one probe), a remaining request is held
    # for this pass and probed in the next one without the bound. 0 = no time bound. Only a context server
    # without tensor parallelism uses it: there the admission runs on one rank, so a wall-clock bound cannot
    # make ranks decide differently.
    probe_budget_us: int = 2000
    # At the release, keep the whole copy when a request waiting at this context server (queued, or active with
    # its first chunk not yet run) shares all but at most one of the chain's full prompt blocks
    # (``dup_keep.DupKeep``): moving it would make that request prefill the moved blocks again. Decided by the
    # first pipeline rank, whose release decision the followers apply. False releases without the check.
    dup_keep: bool = True
    # What a moved chain keeps of the control's behaviour on every stage, as a tuple of
    # ``KEEP_AWAY_TAIL_PARTS``. Context role only.
    # - ``idle_drop``: after a land, the chain's idle child-chain demotion (TLLM_KV_SUBAGENT_IDLE_DROP_S) covers the
    #   landed pages again: they are planned from the chain's anchor and absorbed into its tracked handle without
    #   changing the tracker's order; a chain demoted while away is demoted at once.
    # - ``touch``: on a pipeline, a follower keeps its handle of a chain it did not move (READY before its
    #   release) or already landed; when the first rank lands the chain, the follower moves the chain's FA pages
    #   from the first rank's first released ordinal and its windowed pages to the most-recently-used end, so that
    #   every stage ages the chain from the same instant.
    keep_away_tail: Tuple[str, ...] = KEEP_AWAY_TAIL_PARTS
    # The generation side announces a return when the request is known to finish at the next iteration (overlap
    # scheduler), so the copy runs during that iteration; False announces at the free.
    early_ready: bool = True
    # Iterations before the last one at which the generation side announces the return of a request whose
    # length is fixed (no end id, no stop words: ``ignore_eos``), counted at the fastest possible pace (every
    # draft token accepted), so the copy is done before the request's last iteration; 0 keeps the announcement
    # at the last iteration (``early_ready``). Needs ``early_ready``; other requests are not affected.
    early_return_iters: int = 2
    # The generation side waits this long for every answer, then aborts. It is also the write window W of a
    # return: the generation engine issues no copy of it later than this after its READY left.
    gen_deadline_ms: int = 4000
    # C: a return copy still outstanding this long after its issue ends the generation process (a watchdog of
    # the engine), so every store of a return ends before its READY + W + C.
    copy_bound_s: float = 30.0
    # M: the margin the context side adds to W + C before it reuses, without proof, a destination it handed
    # out (``reuse_after_s``). It covers the generation process's teardown after the watchdog and scheduling.
    reuse_margin_s: float = 86.0
    # A context record away this long is abandoned.
    away_ttl_s: int = 900
    # Pages landed per executor iteration (the rest wait one iteration).
    land_budget_pages: int = 16384
    # A non-full leaf child does not keep its parent (stale endpoints).
    relax_partial_leaves: bool = True
    # Period of the [kv-round-trip-ctx] / [kv-round-trip-gen] summary lines in seconds; 0 = only at shutdown.
    log_s: int = 30
    # ``TRTLLM_KV_ROUND_TRIP_VERIFY``: one of ``VERIFY_MODES``.
    verify: str = "off"

    def __post_init__(self) -> None:
        if self.verify not in VERIFY_MODES:
            raise ValueError(
                f"KvRoundTripConfig.verify={self.verify!r}: expected one of {VERIFY_MODES}"
            )
        if any(p not in KEEP_AWAY_TAIL_PARTS for p in self.keep_away_tail):
            raise ValueError(
                f"KvRoundTripConfig.keep_away_tail={self.keep_away_tail!r}: expected parts of {KEEP_AWAY_TAIL_PARTS}"
            )

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> Optional["KvRoundTripConfig"]:
        """The configuration, or None when ``TRTLLM_KV_ROUND_TRIP`` is off (no other variable is read then).

        Raises:
            ValueError: ``TRTLLM_KV_ROUND_TRIP`` or ``TRTLLM_KV_ROUND_TRIP_VERIFY`` has a bad value, or KV round trip
                is on and another ``TRTLLM_KV_ROUND_TRIP_*`` variable is set.
        """
        env = os.environ if env is None else env
        if not round_trip_enabled(env):
            return None
        unknown = unknown_variables(env)
        if unknown:
            raise ValueError(
                f"unknown KV round trip variable(s) {', '.join(unknown)} (not KV round trip settings): KV round trip "
                f"reads only {ENV} and "
                f"{VERIFY_ENV}; unset them"
            )
        return cls(verify=verify_mode(env))

    @property
    def reuse_after_s(self) -> float:
        """W + C + M: a destination no writer reported is reused this long after the last READY that saw it,
        and a generation record still unanswered this long after its READY / DROP is an error
        (``unexpected_quarantine``)."""
        return self.gen_deadline_ms / 1e3 + float(self.copy_bound_s) + float(self.reuse_margin_s)

    @property
    def verify_on(self) -> bool:
        return self.verify != "off"

    @property
    def verify_blocks(self) -> int:
        """Blocks per return the content check hashes: 0 = off, -1 = every block (``return_path_verify``)."""
        return {"off": 0, "sample": VERIFY_SAMPLE_BLOCKS, "all": -1}[self.verify]

    @property
    def idle_drop_reattach_on(self) -> bool:
        return "idle_drop" in self.keep_away_tail

    @property
    def group_touch_on(self) -> bool:
        return "touch" in self.keep_away_tail

    def budget_slots(self, slot_bytes: int, pool_slots: int = 0) -> Tuple[int, int, int]:
        """``(reserve, worker allocation, follower GPU)`` budgets in slots of ``slot_bytes``.

        ``pool_slots``: the full-attention GPU pool's slot count (0 = unknown: no cap). When the three budgets
        together exceed ``BUDGET_POOL_FRACTION`` of the pool, each is scaled down by the same factor. The worker
        budget is 0 with ``worker_alloc`` off.
        """
        if slot_bytes <= 0:
            return 0, 0, 0
        reserve = (self.reserve_mb << 20) // slot_bytes
        worker = (self.worker_alloc_mb << 20) // slot_bytes if self.worker_alloc else 0
        follower = (self.follower_gpu_mb << 20) // slot_bytes
        total = reserve + worker + follower
        cap = int(BUDGET_POOL_FRACTION * int(pool_slots)) if pool_slots > 0 else 0
        if cap > 0 and total > cap:
            reserve, worker, follower = (
                reserve * cap // total,
                worker * cap // total,
                follower * cap // total,
            )
        return reserve, worker, follower

    def reserve_slots(self, slot_bytes: int, pool_slots: int = 0) -> int:
        """Reserve target in slots of ``slot_bytes`` (the FA pool group's GPU slot size)."""
        return self.budget_slots(slot_bytes, pool_slots)[0]

    def worker_alloc_slots(self, slot_bytes: int, pool_slots: int = 0) -> int:
        """Budget of transport-thread allocations in slots (0 with ``worker_alloc`` off)."""
        return self.budget_slots(slot_bytes, pool_slots)[1]

    def follower_gpu_slots(self, slot_bytes: int, pool_slots: int = 0) -> int:
        return self.budget_slots(slot_bytes, pool_slots)[2]

    def release_cap_slots(
        self, slot_bytes: int, *, pp_follower: bool, worker_alloc: bool, pool_slots: int = 0
    ) -> Optional[int]:
        """Largest release in slots of ``slot_bytes`` a rank makes, or None when it is not capped.

        The bound is the largest destination the rank can obtain without the executor's GPU rung: a reserve
        take is all or nothing, and a worker allocation or a follower's GPU rung asks for the whole destination.
        """
        if slot_bytes <= 0 or self.release_cap == 0 or (self.release_cap == 1 and not pp_follower):
            return None
        reserve, worker, follower = self.budget_slots(slot_bytes, pool_slots)
        slots = reserve
        if worker_alloc:
            slots = max(slots, worker)
        if pp_follower:
            slots = max(slots, follower)
        return slots


@dataclasses.dataclass(frozen=True)
class DeploymentFacts:
    """What the refusal check needs to know about this server (filled by the executor)."""

    kv_cache_manager_v2: bool
    python_transceiver: bool
    block_reuse: bool
    all_reusable: bool
    pp_size: int
    tp_size: int
    cp_size: int
    attention_dp: bool
    pp_lagged_consensus: bool
    defer_close: bool
    beam_width: int
    kv_connector: bool
    pool_rebalance: bool
    # The executor runs the PP stage agreement (``TLLM_PP_STAGE_AGREE=1``); KV round trip needs it with pipeline
    # parallelism (``refusals``).
    pp_stage_agree: bool = False


def refusals(facts: DeploymentFacts) -> Sequence[str]:
    """The requirements KV round trip has that this deployment misses (empty when KV round trip may run); checked at
    start-up.

    A pipeline-parallel server needs the stage agreement (``TLLM_PP_STAGE_AGREE=1``, which the executor runs
    only at tensor_parallel_size 1) whichever role it later takes: on a context server a land can leave the
    stages holding a prefix to different depths (a follower dropped its return while the first rank landed),
    and only the agreement makes every stage start a chunk at the same depth then.
    """
    missing = []
    if not facts.kv_cache_manager_v2:
        missing.append("KVCacheManagerV2")
    if not facts.python_transceiver:
        missing.append("the Python cache transceiver (KvCacheTransceiverV2)")
    # Block reuse is a context-side need only: without it (or without the ALL_REUSABLE policy) the context
    # core never plans a release, and the generation side never parks.
    if facts.pp_size > 1 and not facts.pp_lagged_consensus:
        missing.append("TLLM_PP_DISAGG_LAGGED_CONSENSUS=1 with pipeline parallelism")
    if facts.pp_size > 1 and not facts.pp_stage_agree:
        missing.append("TLLM_PP_STAGE_AGREE=1 with pipeline parallelism")
    if facts.cp_size > 1:
        missing.append("context_parallel_size == 1")
    if facts.defer_close:
        missing.append("TRTLLM_KV_DEFER_CLOSE off")
    if facts.beam_width != 1:
        missing.append("beam width 1")
    if facts.kv_connector:
        missing.append("no KV cache connector")
    if facts.pool_rebalance:
        missing.append("no KV pool rebalancing")
    return missing


def context_refusals(pp_size: int, tp_size: int, *, pp_stage_agree: bool = False) -> Sequence[str]:
    """The requirements of the context role that this server misses (empty when it may release chains).

    A server learns that it is a context server only from its first context-only request, so a refused
    server runs the context role with KV round trip off (no plan, no release, no hold) and logs that at ERROR there,
    while its generation role is unaffected. A tensor-parallel context server is refused because each rank
    resolves a READY racing the release, defers an abandon on its own transport state and decides admission
    holds without a collective, so its ranks could diverge in KV cache state and scheduling. The pipeline rule
    of ``refusals`` (stage agreement) is repeated here for a runtime built without that start-up check.
    """
    missing = []
    if pp_size > 1 and not pp_stage_agree:
        missing.append("TLLM_PP_STAGE_AGREE=1 on a pipeline-parallel context server")
    if tp_size > 1:
        missing.append(
            f"tensor_parallel_size == 1 on a context server (pp={pp_size}, tp={tp_size})"
        )
    return missing

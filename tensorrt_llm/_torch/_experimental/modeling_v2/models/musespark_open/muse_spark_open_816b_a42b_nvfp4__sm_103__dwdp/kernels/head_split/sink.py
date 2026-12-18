# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``ctx_head_split``'s plan sink (``runtime_hooks.HeadSplitSink``): host-only checks of the executor's per-step plan
and this rank's role in it.

The executor builds the plan on every attention-DP rank from the same gathered rows (``pyexecutor/head_split_plan``) and
hands it to ``set_plan`` right before the forward. The sink checks the contract's rules on
the host and turns the plan into this rank's ``Role``: as an owner, which KV heads it keeps and where each share goes;
as a helper, which shares it receives, from whom, and at which offsets of its receive buffer. Every rank derives every
offset from the plan alone, so a pusher knows a helper's offsets without asking. A refused plan (counted by kind,
one WARNING per kind) runs the step unsplit. Nothing here touches the GPU.
"""

from __future__ import annotations

import collections
import dataclasses
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from tensorrt_llm.logger import logger

from ...dispatch import TAG

#: KV heads of a global layer, query heads per KV head, head width (bytes, e4m3), tokens per KV page.
KV_HEADS, Q_PER_KV, HEAD_BYTES, PAGE = 16, 8, 64, 32
#: Bytes of one 2-head share of one sub-page (K or V): 2 heads x 32 tokens x 64 B.
SHARE_SUB_BYTES = 2 * PAGE * HEAD_BYTES
#: Receive capacity per layer parity (measured: helper rx per layer p50 131-164 MiB, p99 336-394 MiB).
RX_CAP = 512 << 20
#: Request ids travel masked to int64 (head_split_plan.REQ_ID_MASK).
REQ_ID_MASK = (1 << 63) - 1
#: The owner's scale words pushed after a share's queries (bmm1 2 x f32, bmm2 f32), padded.
SCALE_PAD = 16
#: TLLM_HEAD_SPLIT_MULTI=1: a plan may ship several shares of one owner to one helper (one data flag and one done flag
#: per (owner, helper) pair, written after the last share). Read identically on every rank;
#: head_split_plan.planner_from_env carries it in the gathered rows.
MULTI_ENV = "TLLM_HEAD_SPLIT_MULTI"


def multi_share_from_env(environ=None) -> bool:
    import os

    raw = (os.environ if environ is None else environ).get(MULTI_ENV, "") or "0"
    if raw not in ("0", "1"):
        raise ValueError(f"{MULTI_ENV} must be 0 or 1, got {raw!r}")
    return raw == "1"


#: Fabric O staging per parity (up to 7 shares x 8,192 new tokens x 2 KiB) and the owner's local gather staging (bytes).
O_CAP = 128 << 20
STG_CAP = 1536 << 20
#: CTAs (512 threads each) of the owner's SM gather into its staging (``runtime.owner_push``). Default 32 (
#: 1.37 ms per 541 MB alone); ``TLLM_HEAD_SPLIT_GATHER_CTAS`` overrides it. The gather is a grid-stride copy, so its
#: bytes do not depend on the count; only its speed does (it rises with the CTA count on shuffled pool pages).
#: The value travels in the gathered rows (``push_path``):
#: ranks that read different values get no plan.
GATHER_CTAS = 32
GATHER_CTAS_ENV = "TLLM_HEAD_SPLIT_GATHER_CTAS"
GATHER_CTAS_MIN, GATHER_CTAS_MAX = 1, 1024


def gather_ctas_from_env(environ=None) -> int:
    """``TLLM_HEAD_SPLIT_GATHER_CTAS``: a decimal integer in [GATHER_CTAS_MIN, GATHER_CTAS_MAX]; unset or empty =
    GATHER_CTAS.

    Raises:
        ValueError: any other value (read at install, so a bad setting stops the start-up on every rank alike).
    """
    import os
    import re

    raw = (os.environ if environ is None else environ).get(GATHER_CTAS_ENV, "").strip()
    if not raw:
        return GATHER_CTAS
    if not re.fullmatch("[0-9]{1,5}", raw) or not GATHER_CTAS_MIN <= int(raw) <= GATHER_CTAS_MAX:
        raise ValueError(
            f"{GATHER_CTAS_ENV} must be an integer in [{GATHER_CTAS_MIN}, {GATHER_CTAS_MAX}], got {raw!r}"
        )
    return int(raw)


#: ``TLLM_HEAD_SPLIT_DIRECT_GATHER=1``: the owner gathers each share straight into its helper's receive slot (SM stores
#: to the peer, one gather launch per share on the copy-engine stream, behind the share's parity credit and ahead of its
#: data flag) instead of gathering into the local staging and pushing it with a copy-engine copy. Same bytes at the same
#: offsets, so the helper side is unchanged. Default off. Travels in the rows (``push_path`` bit 16).
DIRECT_GATHER_ENV = "TLLM_HEAD_SPLIT_DIRECT_GATHER"
PUSH_PATH_DIRECT = 1 << 16


def direct_gather_from_env(environ=None) -> bool:
    """``TLLM_HEAD_SPLIT_DIRECT_GATHER``: '1' on; '0', unset or empty off.

    Raises:
        ValueError: any other value (read at install, like the CTA count).
    """
    import os

    raw = (os.environ if environ is None else environ).get(DIRECT_GATHER_ENV, "").strip() or "0"
    if raw not in ("0", "1"):
        raise ValueError(f"{DIRECT_GATHER_ENV} must be 0 or 1, got {raw!r}")
    return raw == "1"


#: ``TLLM_HEAD_SPLIT_PUSH_CENSUS=1`` (log-only, default off): the owner times its push of every global layer with two
#: CUDA events (the compute stream's arrival at the push -> the copy-engine stream's last data flag: the owner's
#: synchronous stall, credit waits included) and logs one line per owner step (``runtime``). Changes no data and no
#: stream order, so it is not in push_path.
PUSH_CENSUS_ENV = "TLLM_HEAD_SPLIT_PUSH_CENSUS"


def push_census_from_env(environ=None) -> bool:
    """``TLLM_HEAD_SPLIT_PUSH_CENSUS``: '1' on; '0', unset or empty off.

    Raises:
        ValueError: any other value.
    """
    import os

    raw = (os.environ if environ is None else environ).get(PUSH_CENSUS_ENV, "").strip() or "0"
    if raw not in ("0", "1"):
        raise ValueError(f"{PUSH_CENSUS_ENV} must be 0 or 1, got {raw!r}")
    return raw == "1"


def share_kv_bytes(new_len: int, prefix_len: int) -> int:
    """K and V of one 2-head share in the compact receive layout: every page of the chunk, K and V sub-page, 4 KiB
    each."""
    pages = -(-(int(prefix_len) + int(new_len)) // PAGE)
    return 2 * pages * SHARE_SUB_BYTES


def share_q_bytes(new_len: int) -> int:
    """The share's folded e4m3 queries: new tokens x 16 query heads x 64 B."""
    return int(new_len) * 2 * Q_PER_KV * HEAD_BYTES


def share_rx_bytes(new_len: int, prefix_len: int) -> int:
    """A helper's receive bytes for one share, per layer parity (K / V then queries, 4 KiB aligned)."""
    return _align(share_kv_bytes(new_len, prefix_len) + share_q_bytes(new_len) + SCALE_PAD)


def share_o_bytes(new_len: int) -> int:
    """The share's returned O rows: new tokens x 16 query heads x 64 BF16 values."""
    return int(new_len) * 2 * Q_PER_KV * 64 * 2


def _align(n: int, a: int = 4096) -> int:
    return -(-int(n) // a) * a


@dataclasses.dataclass(frozen=True)
class Outgoing:
    """One share this rank (the owner) ships."""

    helper: int
    first_kv_head: int
    rx_offset: int  # into the helper's receive buffer (this parity)
    o_offset: int  # into this owner's O staging (this parity)
    last_to_helper: bool = (
        True  # the last share of this owner to this helper: the data flag is written after it
    )


@dataclasses.dataclass(frozen=True)
class Incoming:
    """One share this rank (a helper) runs."""

    owner: int
    req_id: int
    prefix_len: int
    new_len: int
    first_kv_head: int
    rx_offset: int  # into this helper's receive buffer
    o_offset: int  # into the owner's O staging
    first_of_owner: bool = (
        True  # the first share of this owner on this helper: the data flag is waited before it
    )
    last_of_owner: bool = (
        True  # the last share of this owner on this helper: the done flag is written after it
    )


@dataclasses.dataclass(frozen=True)
class Role:
    """This rank's part of one step's plan."""

    step: int
    digest: int
    #: Owner side: the split chunk (masked request id, prefix, new) and its shares; None when this rank owns nothing.
    chunk: Optional[Tuple[int, int, int]]
    kept_heads: int
    outgoing: Tuple[Outgoing, ...]
    #: Helper side, in plan order.
    incoming: Tuple[Incoming, ...]


class HeadSplitSink:
    """``RuntimeHooks.head_split`` of the dep8 target (``ctx_head_split``)."""

    num_kv_heads = KV_HEADS

    def __init__(
        self,
        rank: int,
        world: int,
        fuse_takes: Callable[[tuple, tuple], bool],
        rx_cap: int = RX_CAP,
        o_cap: int = O_CAP,
        stg_cap: int = STG_CAP,
        fuse_ratio: Optional[Callable[[tuple, tuple], float]] = None,
        kept_ratio: Optional[Callable[[tuple, tuple], Tuple[float, int]]] = None,
        multi_share: Optional[bool] = None,
        gather_ctas: Optional[int] = None,
        direct_gather: Optional[bool] = None,
        push_census: Optional[bool] = None,
    ) -> None:
        """``fuse_takes(q_lens, kv_lens)``: whether FUSE can serve a pure context call (eligibility behind the layers'
        runtime refusal; not the cost model's preference -- a split owner's call is forced onto FUSE). The caps
        are constants (identical on every rank), so a refusal is the same on every rank: no rank ever pushes to, or
        waits on, a rank that refused. ``gather_ctas``: the owner gather's CTAs (None: ``TLLM_HEAD_SPLIT_GATHER_CTAS``,
        default GATHER_CTAS); ``direct_gather``: gather straight into the helpers' receive slots (None:
        ``TLLM_HEAD_SPLIT_DIRECT_GATHER``, default off); ``push_census``: time and log the owner's push (None:
        ``TLLM_HEAD_SPLIT_PUSH_CENSUS``, default off; log-only)."""
        self.rank, self.world = int(rank), int(world)
        #: Whether plans may repeat a helper within one owner's shares (None: ``TLLM_HEAD_SPLIT_MULTI``).
        self.multi_share = multi_share_from_env() if multi_share is None else bool(multi_share)
        self.multi_plans = 0  # accepted plans in which some owner ships two shares to one helper
        self.multi_shares = (
            0  # shares beyond the first of their (owner, helper) pair, over those plans
        )
        self.gather_ctas = (
            gather_ctas_from_env()
            if gather_ctas is None
            else gather_ctas_from_env({GATHER_CTAS_ENV: str(gather_ctas)})
        )
        self.direct_gather = (
            direct_gather_from_env() if direct_gather is None else bool(direct_gather)
        )
        self.push_census = push_census_from_env() if push_census is None else bool(push_census)
        self.rx_cap = int(rx_cap)
        self.o_cap = int(o_cap)
        self.stg_cap = int(stg_cap)
        self._fuse_takes = fuse_takes
        #: ``fuse_ratio(q_lens, kv_lens)``: FUSE's predicted time over the context route's on a whole call (None: 1.0).
        self._fuse_ratio = fuse_ratio
        #: ``kept_ratio(q_lens, kv_lens)``: (ratio, kept-count mask) of the kernel a split owner runs instead of FUSE on
        #: the kept counts the mask names (``head_split.call_kept_ratio``; None: FUSE for every kept count).
        self._kept_ratio = kept_ratio
        self.role: Optional[Role] = None
        self.refusals: "collections.Counter[str]" = collections.Counter()
        self.plans = 0

    # -- the executor's half (head_split_plan.HeadSplitPolicy) -------------------------------------------------
    def fuse_takes(self, q_lens: tuple, kv_lens: tuple, pure_context: bool) -> bool:
        if not pure_context or not q_lens:
            return False
        return bool(self._fuse_takes(tuple(int(x) for x in q_lens), tuple(int(x) for x in kv_lens)))

    def fuse_ratio(self, q_lens: tuple, kv_lens: tuple) -> float:
        """FUSE's predicted time on this rank's whole call over the context route's (``route.fuse_ratio``: 1.0 in the
        deep band); the plan charges a split owner's remaining work at max(1, ratio). Asked only for calls
        ``fuse_takes`` accepts. 1.0 without a ratio function."""
        if self._fuse_ratio is None:
            return 1.0
        return float(
            self._fuse_ratio(tuple(int(x) for x in q_lens), tuple(int(x) for x in kv_lens))
        )

    def kept_ratio(self, q_lens: tuple, kv_lens: tuple) -> Tuple[float, int]:
        """(ratio, mask): the kept-head counts K (bit K // 2) whose split owner runs another kernel than FUSE on this
        call and that kernel's ratio over the context route's (head_split_plan.owner_ratio charges it for those K, the
        FUSE ratio for every other K). (1.0, 0) without a function: FUSE for every K."""
        if self._kept_ratio is None:
            return 1.0, 0
        ratio, mask = self._kept_ratio(
            tuple(int(x) for x in q_lens), tuple(int(x) for x in kv_lens)
        )
        return float(ratio), int(mask)

    @property
    def push_path(self) -> int:
        """The owner data-path word every rank's row carries (``head_split_plan`` push_path; rows that disagree give no
        plan): the gather's CTA count, plus PUSH_PATH_DIRECT when the owner gathers straight into the helpers."""
        return self.gather_ctas | (PUSH_PATH_DIRECT if self.direct_gather else 0)

    def rx_bytes(self, new_len: int, prefix_len: int) -> int:
        return share_rx_bytes(new_len, prefix_len)

    def share_kv_bytes(self, new_len: int, prefix_len: int) -> int:
        """One share's K / V in the owner's gather staging (``stg_cap`` counts these per owner)."""
        return share_kv_bytes(new_len, prefix_len)

    def o_bytes(self, new_len: int) -> int:
        """One share's slot in the owner's O staging (``o_cap`` counts these per owner)."""
        return _align(share_o_bytes(new_len))

    def set_plan(self, plan: Optional[Any]) -> None:
        self.role = None
        if plan is None:
            return
        self.plans += 1
        why = self._refusal(plan)
        if why is not None:
            kind = why.split(":", 1)[0]
            if not self.refusals[kind]:
                logger.warning(
                    f"{TAG} dep8 ctx_head_split: plan of step {plan.step} refused ({why}); the step runs "
                    "unsplit (one warning per kind)"
                )
            self.refusals[kind] += 1
            return
        self.role = role_of(plan, self.rank)
        extra = self._repeats(plan)
        if extra:
            self.multi_plans += 1
            self.multi_shares += extra
            if (
                self.multi_plans == 1
            ):  # first use: proof in a served log that the multi-share path ENGAGED
                per = collections.Counter((s.owner_rank, s.helper_rank) for s in plan.shares)
                logger.info(
                    f"{TAG} dep8 ctx_head_split multi-share ENGAGED "
                    f"(TLLM_HEAD_SPLIT_MULTI): rank {self.rank} step {plan.step} "
                    f"digest {plan.digest:#010x}: {extra} shares beyond the first of their "
                    f"(owner, helper) pair, pairs with "
                    f"several shares "
                    f"{sorted((o, h, n) for (o, h), n in per.items() if n > 1)}; one data flag and one done "
                    "flag per pair"
                )

    @staticmethod
    def _repeats(plan: Any) -> int:
        """Shares beyond the first of their (owner, helper) pair."""
        per = collections.Counter((s.owner_rank, s.helper_rank) for s in plan.shares)
        return sum(n - 1 for n in per.values())

    # -- checks ------------------------------------------------------------------------------------------------
    def _refusal(self, plan: Any) -> Optional[str]:
        chunks = {(c.owner_rank, c.req_id): c for c in plan.chunks}
        if len(chunks) != len(plan.chunks):
            return "duplicate chunk"
        owners = [c.owner_rank for c in plan.chunks]
        if len(set(owners)) != len(owners):
            return "multi-chunk owner: v1 splits one chunk per owner"
        heads: Dict[int, list] = collections.defaultdict(list)
        rx: Dict[int, int] = collections.defaultdict(int)
        for s in plan.shares:
            c = chunks.get((s.owner_rank, s.req_id))
            if c is None:
                return "orphan share: no chunk for its owner / request"
            if not (0 <= s.helper_rank < self.world) or s.helper_rank == s.owner_rank:
                return f"bad helper: {s.helper_rank} for owner {s.owner_rank}"
            if (
                s.num_kv_heads != 2
                or s.first_kv_head % 2
                or not (0 <= s.first_kv_head <= KV_HEADS - 2)
            ):
                return f"bad heads: {s.first_kv_head} x {s.num_kv_heads}"
            heads[s.owner_rank].append(s.first_kv_head)
            rx[s.helper_rank] += share_rx_bytes(c.new_len, c.prefix_len)
        helpers_of: Dict[int, list] = collections.defaultdict(list)
        for s in plan.shares:
            helpers_of[s.owner_rank].append(s.helper_rank)
        for owner, hs in helpers_of.items():
            if len(set(hs)) != len(hs) and not self.multi_share:
                return (
                    f"duplicate helper: owner {owner} ships two shares to one helper (one flag "
                    f"word per pair; TLLM_HEAD_SPLIT_MULTI=0)"
                )
        both = set(helpers_of) & {s.helper_rank for s in plan.shares}
        if both:
            return f"owner also helper: ranks {sorted(both)} (an owner's collect waits ahead of its helper launches)"
        for owner, firsts in heads.items():
            k = len(firsts)
            if sorted(firsts) != list(range(KV_HEADS - 2 * k, KV_HEADS, 2)):
                return f"head map: owner {owner} ships {sorted(firsts)}, not the top {k} pairs"
            if KV_HEADS - 2 * k < 2:
                return f"head map: owner {owner} keeps fewer than 2 heads"
        for helper, b in rx.items():
            if b > self.rx_cap:
                return f"rx cap: helper {helper} {b} > {self.rx_cap} bytes"
        for c in plan.chunks:
            k = len(heads.get(c.owner_rank, ()))
            if k * _align(share_o_bytes(c.new_len)) > self.o_cap:
                return f"o cap: owner {c.owner_rank} {k} x {share_o_bytes(c.new_len)} > {self.o_cap} bytes"
            if k * share_kv_bytes(c.new_len, c.prefix_len) > self.stg_cap:
                return (
                    f"staging cap: owner {c.owner_rank} {k} x "
                    f"{share_kv_bytes(c.new_len, c.prefix_len)} > {self.stg_cap} bytes"
                )
        return None


def role_of(plan: Any, rank: int) -> Role:
    """This rank's role, from the plan alone (every rank computes every offset the same way)."""
    chunks = {(c.owner_rank, c.req_id): c for c in plan.chunks}
    rx_next: Dict[int, int] = collections.defaultdict(int)
    o_next: Dict[int, int] = collections.defaultdict(int)
    outgoing, incoming = [], []
    last_out: Dict[int, int] = {}  # (this owner's) helper -> index of its last share
    mine = [s for s in plan.shares if s.owner_rank == rank]
    for i, s in enumerate(mine):
        last_out[s.helper_rank] = i
    seen_by_owner: Dict[int, int] = collections.defaultdict(
        int
    )  # (this helper's) owner -> shares seen so far
    total_by_owner = collections.Counter(s.owner_rank for s in plan.shares if s.helper_rank == rank)
    n_out = 0
    for s in plan.shares:  # plan order: (owner, req, first head)
        c = chunks[(s.owner_rank, s.req_id)]
        rx_off, o_off = rx_next[s.helper_rank], o_next[s.owner_rank]
        rx_next[s.helper_rank] += share_rx_bytes(c.new_len, c.prefix_len)
        o_next[s.owner_rank] += _align(share_o_bytes(c.new_len))
        if s.owner_rank == rank:
            outgoing.append(
                Outgoing(
                    s.helper_rank, s.first_kv_head, rx_off, o_off, last_out[s.helper_rank] == n_out
                )
            )
            n_out += 1
        if s.helper_rank == rank:
            seen_by_owner[s.owner_rank] += 1
            incoming.append(
                Incoming(
                    s.owner_rank,
                    s.req_id,
                    c.prefix_len,
                    c.new_len,
                    s.first_kv_head,
                    rx_off,
                    o_off,
                    seen_by_owner[s.owner_rank] == 1,
                    seen_by_owner[s.owner_rank] == total_by_owner[s.owner_rank],
                )
            )
    own = next((c for c in plan.chunks if c.owner_rank == rank), None)
    k = len(outgoing)
    return Role(
        step=int(plan.step),
        digest=int(plan.digest),
        chunk=(own.req_id, own.prefix_len, own.new_len) if own is not None and k else None,
        kept_heads=KV_HEADS - 2 * k,
        outgoing=tuple(outgoing),
        incoming=tuple(incoming),
    )


def counters_line(sink: HeadSplitSink) -> str:
    """The per-60-s refusal counters for the engagement line."""
    kinds = ", ".join(f"{k} {v}" for k, v in sorted(sink.refusals.items())) or "none"
    multi = (
        f", multi-share plans {sink.multi_plans} ({sink.multi_shares} repeated shares)"
        if getattr(sink, "multi_share", False)
        else ""
    )
    return f"plans received {sink.plans}, refused by kind: {kinds}{multi}"


__all__: Sequence[str] = (
    "HeadSplitSink",
    "multi_share_from_env",
    "MULTI_ENV",
    "Role",
    "Outgoing",
    "Incoming",
    "role_of",
    "share_rx_bytes",
    "share_kv_bytes",
    "share_q_bytes",
    "share_o_bytes",
    "RX_CAP",
    "counters_line",
    "GATHER_CTAS",
    "GATHER_CTAS_ENV",
    "gather_ctas_from_env",
    "DIRECT_GATHER_ENV",
    "PUSH_PATH_DIRECT",
    "direct_gather_from_env",
    "PUSH_CENSUS_ENV",
    "push_census_from_env",
)

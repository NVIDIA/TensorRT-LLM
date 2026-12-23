# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coherent sliding-window fork anchors across pipeline stages (opt-in).

``TLLM_PP_STAGE_AGREE_FORK_COHERENT=1`` (default off; needs ``TLLM_PP_STAGE_AGREE=1``
and ``TRTLLM_KV_SWA_FORK_ANCHOR=1``).

With ``TRTLLM_KV_SWA_FORK_ANCHOR=1`` a new context cache gives the sliding-window
pages that end at its *fork point* the endpoint eviction priority. The fork
point is the depth at which the prompt's raw token match against this rank's
radix tree ended although the match was pruned shorter: a prefix an earlier
request shares (e.g. sibling requests of one parent request) whose windows are not
resident. Protecting those windows lets the next request that diverges at the
same point resume there.

Under the PP stage agreement only the first rank claims uncapped. Every
follower claims capped at the first rank's proposed depth, and the cap
truncates the match evidence (``_context_reuse_tokens``): a follower's raw
match ends at the cap, so it never sees the fork and gives the windows at the
fork point priority 0, while the first rank gives them 70. Under eviction
pressure the followers then drop exactly the windows the first rank keeps, and
the next sibling's agreed depth falls to the followers' shorter endpoint (the
``agree_lost_vs_best`` class; every follower binds alike, the first rank never).
The first rank also loses its own fork point when a round is lowered, since it
then claims again capped.

With the knob the first rank decides: it records the fork point of its
uncapped claim of each waiting first chunk and sends it with every proposal of
that request on the schedule message (``pp_fork_points``); every stage sets that
fork point on the cache it claims for the request (the first rank on its capped
re-claims), under the same conditions as its own fork detection (at least one
block past the claimed depth, before the endpoint-protected tail). All stages
then protect the same windows, so a prefix survives on every stage or on none.

Eviction priority only: what is matched, the depth every stage agrees on and
the attention math are unchanged (bitwise). Unset, nothing here is built.
"""

import os
import time
from collections import Counter
from typing import Callable, Dict, Mapping, Optional

from tensorrt_llm.logger import logger

FORK_COHERENT_ENV = "TLLM_PP_STAGE_AGREE_FORK_COHERENT"
DEFAULT_LOG_S = 60.0
LOG_PREFIX = "[pp-fork-coherent]"
# Schedule-message attribute (instance attribute; absent when the knob is off).
MESSAGE_ATTR = "pp_fork_points"

# apply_cell outcomes
APPLIED = "applied"
SAME = "same"
COND = "cond"
NO_CELL = "nocell"


def fork_coherent_requested(environ: Optional[Mapping[str, str]] = None) -> bool:
    environ = os.environ if environ is None else environ
    return environ.get(FORK_COHERENT_ENV, "").strip() == "1"


def fork_point_applies(
    fork: int, matched: int, prompt_length: int, tokens_per_block: int, rewind_tokens: int
) -> bool:
    """The condition ``KVCacheManagerV2._set_swa_fork_point`` sets a fork point under.

    At least one block past the claimed depth, and before the endpoint-protected
    tail (which the endpoint priority already covers).
    """
    return fork > 0 and fork - matched >= tokens_per_block and fork < prompt_length - rewind_tokens


class ForkCoherence:
    """Per-rank state; see the module docstring.

    The first rank (``pp_rank == 0``) records the fork point of each uncapped
    claim and ships it with the request's proposals; every stage applies the
    first rank's fork point to its capped claims.
    """

    def __init__(self, pp_rank: int, log_s: float = DEFAULT_LOG_S, tag: str = ""):
        self.pp_rank = int(pp_rank)
        self.log_s = float(log_s)
        self.tag = tag or f"pp_rank {pp_rank}"
        self._leader_forks: Dict[int, int] = {}
        self._inbox: Dict[int, int] = {}
        self.stats: Counter = Counter()
        self._last_log = time.monotonic()

    @classmethod
    def from_env(
        cls, pp_rank: int, environ: Optional[Mapping[str, str]] = None
    ) -> Optional["ForkCoherence"]:
        environ = os.environ if environ is None else environ
        if not fork_coherent_requested(environ):
            return None
        log_s = DEFAULT_LOG_S
        obj = cls(pp_rank, log_s)
        logger.info(
            f"{LOG_PREFIX} {obj.tag}: on ({'decides and ships' if obj.pp_rank == 0 else 'applies'} "
            "the first rank's SWA fork points)"
        )
        return obj

    # ---------------------------------------------------------------- claims
    def on_reserve(
        self,
        request_id: int,
        cap: Optional[int],
        read_cell: Callable[[], Optional[int]],
        apply_cell: Callable[[int], str],
    ) -> None:
        """After this rank claimed (reserved) ``request_id``'s prefix, capped at ``cap``.

        ``read_cell()``: the fork point the claim's cache detected itself (None:
        the cache has no fork cell). ``apply_cell(fork)``: set ``fork`` on that
        cache, returns one of APPLIED / SAME / COND / NO_CELL.
        """
        if self.pp_rank == 0:
            if cap is None:
                self.stats["leader_claims"] += 1
                fork = read_cell()
                if fork:
                    self._leader_forks[request_id] = int(fork)
                    self.stats["leader_forks"] += 1
                else:
                    self._leader_forks.pop(request_id, None)
                self._maybe_log()
                return
            fork = self._leader_forks.get(request_id)
        else:
            fork = self._inbox.get(request_id)
        self.stats["capped_claims"] += 1
        if fork:
            outcome = apply_cell(int(fork))
            self.stats[outcome] += 1
            if outcome == APPLIED:
                self.stats["applied_tokens"] += int(fork)
        self._maybe_log()

    # --------------------------------------------------------------- message
    def outgoing(
        self, proposals: Optional[Mapping[int, Optional[int]]], holds: Callable[[int], bool]
    ) -> Optional[Dict[int, int]]:
        """First rank: the fork points to send with this message's proposals (None: nothing).

        Forgets the fork point of every request the agreement no longer holds.
        """
        if self.pp_rank != 0:
            return None
        for request_id in [r for r in self._leader_forks if not holds(r)]:
            del self._leader_forks[request_id]
        if not proposals:
            return None
        out = {
            request_id: self._leader_forks[request_id]
            for request_id, depth in proposals.items()
            if depth is not None and request_id in self._leader_forks
        }
        if not out:
            return None
        self.stats["shipped"] += len(out)
        return out

    def incoming(self, fork_points: Optional[Mapping[int, int]]) -> None:
        """Follower: the fork points of this iteration's schedule message.

        A follower claims only for the proposals of the message it just
        received (``pre_release`` / ``answer_proposals``), and the first rank
        sends the fork point with every proposal, so the inbox is per message.
        """
        self._inbox = dict(fork_points) if fork_points else {}
        if self._inbox:
            self.stats["received"] += len(self._inbox)

    # -------------------------------------------------------------------- log
    def summary(self) -> str:
        s = self.stats
        return (
            f"{LOG_PREFIX} {self.tag}: leader_claims {s['leader_claims']} leader_forks {s['leader_forks']} "
            f"shipped {s['shipped']} received {s['received']} capped_claims {s['capped_claims']} "
            f"applied {s[APPLIED]} same {s[SAME]} cond {s[COND]} nocell {s[NO_CELL]} "
            f"applied_tokens {s['applied_tokens']} tracked {len(self._leader_forks)}"
        )

    def _maybe_log(self) -> None:
        now = time.monotonic()
        if now - self._last_log >= self.log_s:
            self._last_log = now
            logger.info(self.summary())

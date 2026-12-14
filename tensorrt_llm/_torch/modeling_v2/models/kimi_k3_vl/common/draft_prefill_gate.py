# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The drafter-prefill policy of a disaggregated DSpark deployment.

The policy is one mode for the whole run, fixed when the worker is built:

* ``skip=False``: every prompt's drafter context is built on the context server and transferred, and
  the generation server seeds the drafter warm at the prompt length.
* ``skip=True``: no prompt's drafter context is built. The context server skips the drafter prefill and does not
  send the draft pages; the generation server starts every request's drafter from an empty context that then
  holds only the request's own accepted tokens, numbered from the slot start.

The mode never depends on a request, a prompt length, a drafted token, an accepted length or an output
position: it applies to every request alike. The Kimi K3 Helix16 generation target runs with ``skip=True`` on
this tree: its drafter layers are private to the generation server, so no drafter context arrives with a
request. This module imports nothing from the engine.
"""

from __future__ import annotations

from collections import OrderedDict

from tensorrt_llm.logger import logger

__all__ = ["DraftPrefillGate"]


class DraftPrefillGate:
    """One worker's view of the policy: counters and one log line per request.

    The mode is fixed at construction. The memo only keeps the log and the counters once per request.
    """

    _MEMO_CAP = 8192

    def __init__(self, skip: bool, role: str = "worker"):
        self.skip = skip
        self.role = role
        self.skipped_requests = 0  # first sightings per phase
        self.reseeds = 0
        # request ids seen by each phase; one worker may serve both (aggregated serving)
        self._memo: "OrderedDict[tuple[str, int], bool]" = OrderedDict()

    @property
    def enabled(self) -> bool:
        return self.skip

    def _note(self, phase: str, request_id: int) -> bool:
        """Count and log a request the first time ``phase`` ("context" or "generation") sees it; True when
        that phase saw it before."""
        key = (phase, request_id)
        if key in self._memo:
            self._memo.move_to_end(key)
            return True
        self._memo[key] = True
        while len(self._memo) > self._MEMO_CAP:
            self._memo.popitem(last=False)
        self.skipped_requests += 1
        logger.info(
            f"DSpark draft prefill gate [{self.role}]: request {request_id}: drafter context "
            f"skipped ({phase}); skipped so far {self.skipped_requests}"
        )
        return False

    def generation_slot_is_cold(self, req_to_slot: dict, slot: int, position: int) -> bool:
        """Whether the generation row that owns ``slot`` (just assigned by the engine) starts with an empty
        drafter context, seeded at absolute ``position`` (its first decode position).

        A request that lost its slot and is seeded again restarts its own-token history, which only costs
        acceptance; such a reseed is counted while the memo still knows the request.
        """
        if not self.skip:
            return False
        for request_id, owned in req_to_slot.items():
            if owned == slot:
                if self._note("generation", request_id):
                    self.reseeds += 1
                    logger.warning(
                        f"DSpark draft prefill gate [{self.role}]: request {request_id} was seeded "
                        f"again at position {position}; reseeds so far {self.reseeds}"
                    )
                break
        return True

    def context_rows_cold(self, request_ids, num_contexts: int) -> list[bool]:
        """Per context row of a batch: whether its drafter context is skipped (all of them when the policy is
        on, none otherwise). A request is counted and logged on its first chunk only.

        Raises:
            RuntimeError: the batch has fewer request ids than context rows.
        """
        if not self.skip:
            return [False] * num_contexts
        if len(request_ids) < num_contexts:
            raise RuntimeError("DSpark draft prefill gate: the batch lacks a request id for a context row")
        for i in range(num_contexts):
            self._note("context", request_ids[i])
        return [True] * num_contexts

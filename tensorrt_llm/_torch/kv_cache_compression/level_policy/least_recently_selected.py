# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Least recently selected: the reference policy for hot / cold KV precision tiers.

A subclass of :class:`KvLevelPolicy` that overrides three decision points (``on_request_init``,
``on_generation_step_end``, ``on_request_last_step``), decides from page information (where the blocks of a
request are, how full gpu.hi is, which blocks sparse attention selected) and moves pages with
``LevelApi.transfer``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np

from .base import KvLevelPolicy, StepInfo
from .level_api import GPU_HI, GPU_LO, TransferResult, request_id_of

if TYPE_CHECKING:
    from ...pyexecutor.llm_request import LlmRequest

_NEVER = np.iinfo(np.int64).max


class SelectionSource(Protocol):
    """Tells the policy which blocks sparse attention selected in the step that just ran."""

    def selected_blocks(self, scheduled_batch) -> Mapping[int, Sequence[int]]:
        """Request id -> ordinals of the blocks that held a selected token since the last call.

        A source may also have ``on_generation_step(scheduled_batch)``; the policy then calls it
        after every generation step, also the ones it does not sample.

        A source that can count has ``selection_counts(scheduled_batch)`` as well: request id ->
        per block, how many selected positions fell into it since the last call. The policy then
        asks that instead of this method.
        """


@dataclass
class _RequestRecord:
    # Per block: the step of its last selection. 0 = never selected, which is the coldest.
    last_selected: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    # Per block: the first round that may ask for it again. 0 = it never came back BUSY; among
    # the blocks that did, the smaller the number, the longer the block has waited.
    skip_until: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    # Per block: how often it was selected lately. The selected positions a counting source
    # reported for it, halved at the end of every round. Stays 0 with a source that only names
    # the selected blocks.
    heat: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float64))

    def grow(self, num_blocks: int) -> None:
        extra = num_blocks - self.last_selected.size
        if extra > 0:
            self.last_selected = np.concatenate([self.last_selected, np.zeros(extra, np.int64)])
            self.skip_until = np.concatenate([self.skip_until, np.zeros(extra, np.int64)])
            self.heat = np.concatenate([self.heat, np.zeros(extra, np.float64)])


class LeastRecentlySelectedPolicy(KvLevelPolicy):
    """Move the blocks that sparse attention selected longest ago from gpu.hi to gpu.lo.

    Every ``sample_period`` generation steps the policy notes which blocks were selected. Every
    ``period`` steps, while requests hold more than ``hot_fraction`` of gpu.hi, it moves up to
    ``max_blocks_per_round`` blocks, coldest first, across the running requests. The first
    ``protect_first_n`` tokens, the last ``protect_last_n`` tokens and the tail speculative
    decoding may rewind stay. Nothing is moved back: a low-precision block gains nothing in
    gpu.hi.

    Coldest first means: selected longest ago; among blocks selected equally long ago, the one
    selected least often lately (its ``heat``, when the source counts); then the earliest. With
    a large top-k every block of a prompt holds a selected token in every step (GLM-5.2: 2048
    of about 5000 tokens per layer, real-model run cfg-glm-lrs3), so the time of the last
    selection alone tells nothing there, and how often a block's tokens are selected does.

    A block another request has locked (``BUSY``) is left alone for ``busy_backoff_rounds``
    rounds. After that it is asked for behind the blocks that never came back ``BUSY``, the one
    that has waited longest first. So the shared prompt, which is rarely selected and stays
    locked, does not use up every round, however long it is. A block the manager refuses
    (``NOT_ALLOWED``) is not asked for again.

    The policy needs a :class:`SelectionSource`. For the DSA family and DeepSeek-V4 the
    manager's level-mix runtime passes ``dsa_selection.DsaSelectionSource``, which counts on the
    device, where the two-level read path gathers the selected rows of every layer, the blocks
    each generation row selected. Another attention backend passes its own source to the
    constructor (through its own ``register_level_policy`` factory).
    """

    busy_backoff_rounds = 4
    requires_levels = (GPU_LO,)
    requires_transfers = ((GPU_HI, GPU_LO),)
    #: The method's own default share: gpu.lo takes 0.7 of the GPU KV budget
    #: (``kv_cache_config.level_mix.gpu_lo_fraction`` pins another).
    default_lo_fraction = {"gpu": 0.7}

    def __init__(
        self,
        config,
        *,
        pretrained_config=None,
        model_engine=None,
        selection_source: Optional[SelectionSource] = None,
    ) -> None:
        super().__init__(config, pretrained_config=pretrained_config, model_engine=model_engine)
        self._source = selection_source
        self._records: Dict[int, _RequestRecord] = {}
        self._step = 0
        self._round = 0
        self.demote_rounds = 0  # rounds in which gpu.hi was above hot_fraction
        self.sampled_steps = 0
        self.selected_blocks_seen = 0  # (request, block) selections noted so far
        self.blocks_moved = 0  # blocks this policy moved to gpu.lo
        self.moved_heat = 0.0  # sum of their heat when they moved
        # After the last round: the blocks of the running requests that may move (outside the
        # protected head and tail) and are still in gpu.hi, and the sum of their heat.
        self.blocks_kept_hot = 0
        self.kept_hot_heat = 0.0
        # (generation step, blocks) that requests which finished in the pass of that step moved at their
        # last decision point, ahead of the step's round: they count against the round's budget.
        self._moved_ahead = (0, 0)

    def bind_level_api(self, api) -> None:
        super().bind_level_api(api)
        if self._source is None:
            # The selection the manager's own reader counts (registered as the block counter "selected").
            activate = getattr(api, "block_counter_source", None)
            self._source = activate("selected") if activate is not None else None
        if self._source is None:
            raise ValueError(
                f"level policy {self.config.name!r} needs to know which blocks sparse attention "
                "selects, but no selection source is available for this attention backend in "
                "this version. Use another policy, or create the policy with selection_source=."
            )

    def on_request_init(self, request: "LlmRequest", **kwargs) -> None:
        if not request.is_dummy:
            self._records[request.py_request_id] = _RequestRecord()

    def forget_request(self, request_id: int) -> None:
        super().forget_request(request_id)
        self._records.pop(request_id, None)

    def stats(self) -> Dict[str, object]:
        return {
            "policy_rounds": self._round,
            "policy_demote_rounds": self.demote_rounds,
            "policy_sampled_steps": self.sampled_steps,
            "policy_selected_blocks_seen": self.selected_blocks_seen,
            "policy_blocks_moved": self.blocks_moved,
            "policy_blocks_kept_hot": self.blocks_kept_hot,
            # Mean heat (selected positions lately, see _RequestRecord.heat) of the blocks when
            # they moved, and of the blocks kept hot at the last round.
            "policy_moved_mean_heat": round(self.moved_heat / max(1, self.blocks_moved), 2),
            "policy_kept_hot_mean_heat": round(self.kept_hot_heat / max(1, self.blocks_kept_hot), 2),
        }

    def on_request_last_step(self, request: "LlmRequest", step: Optional[StepInfo] = None, **kwargs) -> None:
        """The last decision point of a request that finished (the executor's drive).

        This method decides in ``on_generation_step_end``, which the executor delivers for the batch after
        the requests that finished in it were freed: the round of the pass a request ends in would leave it
        out, while a policy the manager drives itself still finds it running. So when that pass is a round
        and the request was a generation request of it, the request takes its part of the round here,
        first; what it moves counts against the round's budget. The selection of the request's last step is
        not in its record: the source is read once per pass, for the whole batch, at the step end.
        """
        super().on_request_last_step(request, step)
        record = self._records.get(request_id_of(request))
        step_now = self._step + 1  # the generation step end of this pass has not come yet
        if record is None or getattr(step, "kind", "generation") != "generation":
            return
        if step_now % self.config.period or not self.kv.is_running(request):
            return
        if not self.kv.levels()[0].used_fraction > self.config.hot_fraction:  # level 0 is gpu.hi
            return
        spent = self._moved_ahead[1] if self._moved_ahead[0] == step_now else 0
        budget = self.config.max_blocks_per_round - spent
        budget_left, _ = self._demote(request, record, budget, self._round + 1)
        self._moved_ahead = (step_now, self.config.max_blocks_per_round - budget_left)

    def on_generation_step_end(self, scheduled_batch, **kwargs) -> None:
        self._step += 1
        note_step = getattr(self._source, "on_generation_step", None)
        if note_step is not None:
            note_step(scheduled_batch)
        if self._step % self.config.sample_period == 0:
            self._sample(scheduled_batch)
        if self._step % self.config.period == 0:
            self._round += 1
            demote = self.kv.levels()[0].used_fraction > self.config.hot_fraction  # level 0 is gpu.hi
            if demote:
                self.demote_rounds += 1
            self._run_round(scheduled_batch, demote)

    def _sample(self, scheduled_batch) -> None:
        self.sampled_steps += 1
        counts_of = getattr(self._source, "selection_counts", None)
        if counts_of is not None:
            for request_id, counts in counts_of(scheduled_batch).items():
                record = self._records.get(request_id)
                if record is None:
                    continue
                counts = np.asarray(counts, dtype=np.int64)
                blocks = np.flatnonzero(counts > 0)
                self.selected_blocks_seen += int(blocks.size)
                if blocks.size:
                    record.grow(int(blocks.max()) + 1)
                    record.last_selected[blocks] = self._step
                    record.heat[blocks] += counts[blocks]
            return
        for request_id, blocks in self._source.selected_blocks(scheduled_batch).items():
            record = self._records.get(request_id)
            if record is None:
                continue
            self.selected_blocks_seen += len(blocks)
            blocks = np.asarray(blocks, dtype=np.int64)
            # A top-k buffer pads its rows with -1; as an index that would mean the last block.
            blocks = blocks[blocks >= 0]
            if blocks.size:
                record.grow(int(blocks.max()) + 1)
                record.last_selected[blocks] = self._step

    def _run_round(self, scheduled_batch, demote: bool) -> None:
        """One round: with ``demote``, move the coldest blocks of the running requests until the
        round's budget is used or gpu.lo is full; then note what stays hot and age the heat."""
        budget = self.config.max_blocks_per_round if demote else 0
        if demote and self._moved_ahead[0] == self._step:
            # Requests that finished in this pass took their part of the round at their last decision point.
            budget = max(0, budget - self._moved_ahead[1])
        kept, kept_heat = 0, 0.0
        for request in scheduled_batch.generation_requests:
            record = self._records.get(request.py_request_id)
            if record is None or not self.kv.is_running(request):
                continue
            budget, left = self._demote(request, record, budget, self._round)
            kept += int(left.size)
            kept_heat += float(record.heat[left].sum())
        self.blocks_kept_hot, self.kept_hot_heat = kept, kept_heat
        for record in self._records.values():
            record.heat *= 0.5

    def _demote(
        self, request: "LlmRequest", record: _RequestRecord, budget: int, round_now: int
    ) -> Tuple[int, np.ndarray]:
        """One request's part of round ``round_now``: its coldest movable blocks go to gpu.lo while the
        round's budget lasts. Returns what is left of the budget and the movable blocks of the request that
        stay in gpu.hi."""
        request_id = request_id_of(request)
        hot = self._movable_hot_blocks(request, record)
        moved = []
        if budget > 0 and hot.size:
            coldest = self._coldest(record, hot, budget, round_now)
            if coldest.size:
                asked = coldest.tolist()
                answers = self.kv.transfer({request_id: asked}, GPU_LO)[request_id]
                by_answer = {answer: [] for answer in TransferResult}
                for block, answer in zip(asked, answers):
                    by_answer[answer].append(block)
                record.skip_until[by_answer[TransferResult.BUSY]] = round_now + 1 + self.busy_backoff_rounds
                refused = by_answer[TransferResult.NOT_ALLOWED] + by_answer[TransferResult.NO_PAGE]
                record.skip_until[refused] = _NEVER
                moved = by_answer[TransferResult.MOVED]
                self.blocks_moved += len(moved)
                self.moved_heat += float(record.heat[moved].sum())
                budget -= len(moved)
                if by_answer[TransferResult.NO_SPACE]:  # gpu.lo is full
                    budget = 0
        left = np.setdiff1d(hot, np.asarray(moved, dtype=np.int64), assume_unique=True)
        return budget, left

    def _movable_hot_blocks(self, request: "LlmRequest", record: _RequestRecord) -> np.ndarray:
        """Ascending ordinals of the blocks of ``request`` that are in gpu.hi and may move: the
        committed full blocks outside the protected head and tail."""
        tokens_per_block = self.kv.tokens_per_block
        first = -(-self.config.protect_first_n // tokens_per_block)
        keep = max(self.config.protect_last_n, self.kv.rewind_tail_tokens)
        end = max(0, self._committed_tokens(request) - keep) // tokens_per_block
        if end <= first:
            return np.zeros(0, np.int64)
        record.grow(end)
        levels = np.asarray(self.kv.blocks(request).level)[first:end]  # cache level 0 is gpu.hi
        return first + np.flatnonzero(levels == 0)

    def _coldest(self, record: _RequestRecord, hot: np.ndarray, count: int, round_now: int) -> np.ndarray:
        """Ascending ordinals of the ``count`` blocks of ``hot`` to ask for in round ``round_now``.

        The coldest blocks that may move. A block that came back ``BUSY`` before stands behind
        all that did not.
        """
        blocks = hot[record.skip_until[hot] <= round_now]
        # Coldest first: selected longest ago; among those, selected least often lately; among
        # equally cold blocks the earliest.
        order = np.lexsort((blocks, record.heat[blocks], record.last_selected[blocks]))
        blocks = blocks[order]
        # Then, keeping that order among equals: the blocks that never came back BUSY (0), and
        # behind them the ones that did, longest-waiting first. Ordered by coldness alone, a
        # long prompt that stays locked would be asked for in every round, because it is the
        # coldest, and no other block would ever be asked.
        waited = np.argsort(record.skip_until[blocks], kind="stable")
        return np.sort(blocks[waited][:count])

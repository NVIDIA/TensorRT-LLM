# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The speculative-decoding metadata the target's DSpark worker is written against.

:class:`K3UllSpecMetadata` is this tree's ``DFlashSpecMetadata`` (the standalone DSpark drafter's
metadata) with two contracts of the target's worker:

* **Drafter slots** (``prepare``). Every generation request gets a drafter context slot the first
  time it reaches the worker; the slot's context length and the batch-to-slot map are written with
  the worker's own helpers (``_assign_slot``, ``_seed_generation_slot``, ``_write_ctx_len``,
  ``_batch_to_slot_buffer``). The drafter starts cold on this runtime (its layers are private to the
  generation server, so no drafter context arrives with a request): a new slot starts empty and
  holds only the request's own accepted tokens, numbered from the slot start. The seed therefore
  needs no host positions.
* **Philox windows** (``_populate_request_rng_state``). Each request owns windows of
  ``rng_window_stride`` offsets; slot ``j`` of a window starts at ``+ j * _RNG_SLOT_SPAN`` and
  serves the request's ``j``-th sampled row: its verify rows first, then the draft steps
  (``rng_draft_slot``), then the acceptance kernel (``rng_accept_slot``). With the shared-noise
  draft (``TLLM_DSPARK_SHARED_NOISE_DRAFT=1``) a request's windows depend on the request alone
  (``shared_noise_draft.request_window_base``), so the draft for the next step can use that step's
  noise. Only the target's worker reads these buffers: this tree's sampler reads the worker's
  outputs.

It also refuses requests with logits post-processors (``populate_sampling_params_for_one_model``):
the worker's acceptance kernel samples before the engine would apply them to the step's logits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

import numpy as np
import torch

from tensorrt_llm._torch.pyexecutor.input_commit import active_input_commit
from tensorrt_llm._torch.pyexecutor.llm_request import ATTENTION_DP_DUMMY_REQUEST_ID
from tensorrt_llm._torch.speculative.dflash import DFlashSpecMetadata
from tensorrt_llm._torch.speculative.interface import DEFAULT_SAMPLING_SEED
from tensorrt_llm._torch.speculative.shared_noise_draft import (
    request_window_base,
    shared_noise_draft_enabled,
)
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger

from .compat import _RNG_SLOT_SPAN

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest

#: Offsets below which no unseeded request draws, so that a user seed equal to
#: ``DEFAULT_SAMPLING_SEED`` never replays an unseeded request's windows.
UNSEEDED_OFFSET_BASE = 1 << 62
#: ``_rng_window_counter`` key of the window counter all unseeded requests share (without the
#: shared-noise draft). A string, so it cannot collide with a slot id.
_UNSEEDED_RNG_WINDOW_KEY = "unseeded"


def _upload(dst: torch.Tensor, values) -> None:
    """Host integer ``values`` into ``dst[:len(values)]``, through the step's input commit when
    one is open (as this tree's metadata uploads its inputs)."""
    values = np.asarray(values, dtype=np.int64).tolist()
    n = len(values)
    input_commit = active_input_commit()
    if input_commit is not None:
        input_commit.stage(dst[:n], values)
        return
    host = torch.tensor(values, dtype=dst.dtype, pin_memory=prefer_pinned())
    dst[:n].copy_(host, non_blocking=True)


@dataclass
class K3UllSpecMetadata(DFlashSpecMetadata):
    """``DFlashSpecMetadata`` with the target worker's slot and Philox-window contracts (see the
    module docstring)."""

    # The target's worker serves uniform verify lengths only (each request verifies 1 + K tokens).
    is_ragged_verify: bool = False
    # This runtime hands the spec metadata no host positions; the cold seed does not read them.
    host_position_ids: Optional[list] = None
    # seq_slot -> request id of a seeded slot's current owner (its window counter restarts when a
    # new request takes the slot over). Held in a dict so CUDA-graph copies share it.
    _rng_slot_owner: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ Philox windows

    @property
    def _rng_target_slots(self) -> int:
        return self.max_total_draft_tokens + 1 if self.is_spec_dec_tree else self.max_draft_len + 1

    def rng_draft_slot(self, draft_step: int) -> int:
        """Window slot of a draft launch, or of a block sampler's first row."""
        return self._rng_target_slots + draft_step

    @property
    def rng_accept_slot(self) -> int:
        """Window slot of the acceptance kernel."""
        return self._rng_target_slots + self.max_draft_len

    @property
    def rng_window_stride(self) -> int:
        """Philox offsets between a request's consecutive step windows."""
        return (self.rng_accept_slot + 1) * _RNG_SLOT_SPAN

    def _take_rng_window_offsets(
        self, requests: list["LlmRequest"], seeded: list[bool]
    ) -> list[int]:
        """The base of a fresh Philox offset window for each request (see the module docstring)."""
        window = self.rng_window_stride
        per_request = shared_noise_draft_enabled()
        offsets: list[int] = []
        for request, is_seeded in zip(requests, seeded):
            # Dummy/padding requests (no slot) are unseeded: they draw from the shared counter
            # like any other unseeded request and never perturb a real slot's stream.
            if is_seeded:
                key = request.py_seq_slot
                # A recycled slot still carries the finished request's counter; start the
                # newcomer at 0 so a seeded stream never depends on its slot's history.
                if self._rng_slot_owner.get(key) != request.py_request_id:
                    self._rng_slot_owner[key] = request.py_request_id
                    self._rng_window_counter[key] = 0
                base = 0
            else:
                key = _UNSEEDED_RNG_WINDOW_KEY
                base = UNSEEDED_OFFSET_BASE
            if per_request:
                if is_seeded:
                    step = self._rng_window_counter.get(key, 0)
                    self._rng_window_counter[key] = step + 1
                else:
                    step = getattr(request, "py_rng_window_step", 0)
                    request.py_rng_window_step = step + 1
                base = request_window_base(
                    base, request.py_request_id, request.py_seq_slot, is_seeded
                )
            else:
                step = self._rng_window_counter.get(key, 0)
                self._rng_window_counter[key] = step + 1
            offsets.append(base + step * window)
        return offsets

    def _populate_request_rng_state(
        self, requests: list["LlmRequest"], per_request_normalized: list[tuple]
    ) -> None:
        """Fill the per-request and per-row Philox seed/offset buffers of this batch.

        ``request_seeds`` / ``request_offsets``: one entry per request (the window base).
        ``seeds`` / ``offsets``: one entry per sampled row; row ``j`` of a request draws from
        window slot ``j`` (``offset + j * _RNG_SLOT_SPAN``). A request without a seed uses
        ``DEFAULT_SAMPLING_SEED``. An all-greedy batch only advances the window counters.
        """
        from tensorrt_llm._torch.pyexecutor.sampler.sampler_common import request_random_seed

        user_seeds = [request_random_seed(request) for request in requests]
        request_offsets = self._take_rng_window_offsets(
            requests, [seed is not None for seed in user_seeds]
        )
        num_tokens_per_request = np.array([n for *_, n in per_request_normalized], dtype=np.int64)
        num_rows = int(num_tokens_per_request.sum())
        assert len(requests) <= self.max_num_requests, (
            f"batch has {len(requests)} requests but max_num_requests is {self.max_num_requests}"
        )
        # Allocated on greedy steps too: sampled graphs keep these addresses.
        if self.request_seeds is None or self.request_seeds.numel() < self.max_num_requests:
            self.request_seeds = torch.zeros(
                self.max_num_requests, dtype=torch.int64, device="cuda"
            )
            self.request_offsets = torch.zeros(
                self.max_num_requests, dtype=torch.int64, device="cuda"
            )
        if self.seeds is None or self.seeds.numel() < num_rows:
            capacity = max(
                num_rows, self.temperatures.numel() if self.temperatures is not None else 0
            )
            self.seeds = torch.zeros(capacity, dtype=torch.int64, device="cuda")
            self.offsets = torch.zeros(capacity, dtype=torch.int64, device="cuda")
        if self.is_all_greedy_sample:
            return

        request_seeds = np.array(
            [DEFAULT_SAMPLING_SEED if seed is None else seed for seed in user_seeds],
            dtype=np.int64,
        )
        request_offsets = np.array(request_offsets, dtype=np.int64)
        flat_seeds = np.repeat(request_seeds, num_tokens_per_request)
        row_starts = np.cumsum(num_tokens_per_request) - num_tokens_per_request
        row_in_request = np.arange(num_rows, dtype=np.int64) - np.repeat(
            row_starts, num_tokens_per_request
        )
        flat_offsets = (
            np.repeat(request_offsets, num_tokens_per_request) + row_in_request * _RNG_SLOT_SPAN
        )
        _upload(self.request_seeds, request_seeds)
        _upload(self.request_offsets, request_offsets)
        _upload(self.seeds, flat_seeds)
        _upload(self.offsets, flat_offsets)

    # ------------------------------------------------------------------ sampling

    def populate_sampling_params_for_one_model(self, requests: list["LlmRequest"]) -> None:
        """The base class's sampling parameters; refuses logits post-processors, which the engine
        applies to the step's logits after the worker has already sampled and accepted."""
        for request in requests:
            if getattr(request, "py_logits_post_processors", None):
                raise ValueError(
                    f"Kimi K3 ULL does not serve logits post-processors (request "
                    f"{request.py_request_id})"
                )
        super().populate_sampling_params_for_one_model(requests)

    # ------------------------------------------------------------------ drafter slots

    def prepare(self) -> None:
        assert self.request_ids is not None
        num_seqs = len(self.request_ids)
        _upload(self.batch_indices_cuda, np.arange(num_seqs, dtype=np.int64))

        worker = getattr(self, "_dflash_worker", None)
        if worker is None or not worker._ctx_buf_inited:
            return
        # Slot lengths written in one batch: evicted slots are emptied, new ones seeded below.
        current = set(self.request_ids)
        updates, bases = {}, {}
        for rid in list(worker._req_to_slot.keys()):
            if rid not in current:
                slot = worker._req_to_slot.pop(rid)
                updates[slot] = 0
                worker._req_ctx_pos.pop(rid, None)
                worker._free_slots.append(slot)

        # A generation server receives the prompt KV instead of prefilling, so every generation
        # request gets its slot here, the first time it is seen.
        num_contexts = max(0, num_seqs - self.num_generations)
        cold = bool(worker._draft_prefill_gate.skip)
        for rid in self.request_ids[num_contexts:]:
            if (
                rid == ATTENTION_DP_DUMMY_REQUEST_ID
                or rid >= worker._graph_dummy_id_floor
                or rid in worker._req_to_slot
            ):
                continue
            slot = worker._assign_slot(rid, updates=updates, bases=bases)
            if slot is None:
                # Not fatal: spec decoding is lossless, the dummy slot only costs acceptance.
                logger.warning(
                    f"Kimi K3 DSpark: no free drafter slot for generation request {rid}; it "
                    "shares the dummy slot and will draft poorly."
                )
                continue
            if not cold:
                raise RuntimeError(
                    "Kimi K3 DSpark: a warm drafter seed needs the request's host position and "
                    "the drafter context of its prompt, which this runtime does not provide; the "
                    "generation target runs with a cold drafter (skip the drafter prefill)."
                )
            # A cold slot starts empty: its absolute position is not read.
            worker._seed_generation_slot(slot, 0, updates, bases)
        worker._write_ctx_len(updates, bases)

        # Unknown request ids (CUDA-graph padding, warmup and attention-DP dummies) use the dummy
        # slot, so they never write a real request's context.
        mapping = torch.tensor(
            [
                worker._dummy_slot
                if i >= num_contexts and rid == ATTENTION_DP_DUMMY_REQUEST_ID
                else worker._req_to_slot.get(rid, worker._dummy_slot)
                for i, rid in enumerate(self.request_ids)
            ],
            dtype=torch.long,
        )
        worker._batch_to_slot_buffer.update(mapping)


__all__ = ["K3UllSpecMetadata", "UNSEEDED_OFFSET_BASE"]

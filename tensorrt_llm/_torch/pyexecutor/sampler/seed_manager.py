# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared per-request Philox RNG state for ``TorchSampler`` and one-model speculative decoding.

``_SeedManager`` centralizes Philox ``(seed, offset)`` lifecycle management:
seeded vs unseeded initialization, request ownership tracking on slot reuse,
monotonically advancing unseeded offsets starting at ``UNSEEDED_OFFSET_BASE``,
and state sharing across eager execution and CUDA graph replay. Path-specific
random-number consumption stays explicit at the call sites:

- ``TorchSampler`` observes requests (seeding new occupants at their sequence
  position) and draws one offset per logits row via :meth:`take_row_seeds`.
- ``SpecMetadata`` draws one fixed-width offset window per request per sampling
  pass via :meth:`take_request_windows`, leaving the target/draft/acceptance
  slot layout inside that window to the speculative path.
"""

from typing import Optional, Sequence

import torch

from tensorrt_llm._utils import prefer_pinned

from ..llm_request import LlmRequest
from .ops.custom import UNSEEDED_OFFSET_BASE
from .sampler_common import RequestSeeds, request_random_seed

# Philox seed for requests that did not specify ``SamplingParams.seed``. Fixed
# across ranks for multi-GPU consistency; unseeded streams are separated from
# each other and from any seeded request (including one whose seed equals this
# constant) by the shared counter starting at ``UNSEEDED_OFFSET_BASE``.
DEFAULT_SAMPLING_SEED = 42

__all__ = ["DEFAULT_SAMPLING_SEED", "_SeedManager"]


def _sequence_position(request: LlmRequest) -> int:
    """Position, in the whole sequence, of the next token ``request`` samples.

    On a disaggregated Helix generation worker each CP rank holds only its
    slice of the prompt, so ``get_num_tokens(0)`` counts that slice and can
    differ between the ranks. Every rank holds the whole prompt's length in
    ``total_input_len_cp`` and appends the same generated tokens to its
    ``py_prompt_len`` prompt tokens, so the sum below is the same on every
    rank. When the prompt is not sliced the two lengths are equal and this is
    ``get_num_tokens(0)``. It subtracts ``py_prompt_len`` rather than
    ``prompt_len`` because a non-recompute pause sets ``prompt_len`` to the
    token count but leaves ``total_input_len_cp`` and ``py_prompt_len``
    unchanged.
    """
    num_tokens = request.get_num_tokens(0)
    total_input_len = getattr(request, "total_input_len_cp", None)
    if total_input_len is None:
        return num_tokens
    return total_input_len + num_tokens - request.py_prompt_len


class _SeedManager:
    """Shared Philox ``(seed, offset)`` lifecycle manager for sampling paths.

    A seeded request's RNG stream must not depend on which other requests
    share its batch, so it cannot come from a single batch-wide
    ``torch.Generator`` whose state advances by the batch's total draw count.
    Instead every row is sampled with its own Philox ``(seed, offset)``, and
    the kernels keep the row index out of per-row streams, so a row's draws
    depend on that pair alone.

    - A seeded request uses its own seed and a per-slot offset counter tracked
      by ``py_seq_slot`` and ``py_request_id``. When a different request takes
      over a slot, its seed and starting offset are re-initialized so a seeded
      request's stream never depends on the slot's prior occupant.
    - An unseeded request (or a dummy/padding request with ``py_seq_slot is
      None``) uses ``global_seed`` and draws from one shared counter starting at
      ``UNSEEDED_OFFSET_BASE`` that only ever grows. Unseeded requests
      therefore never replay each other's streams or their own earlier steps,
      nor the stream of a request whose seed equals ``global_seed``.
    - Sharing one ``_SeedManager`` instance across eager and CUDA-graph views
      (e.g. via ``TorchSampler`` or ``SpecMetadata.create_cuda_graph_metadata``)
      keeps both views advancing the same per-slot and unseeded streams.
    """

    def __init__(
        self,
        *,
        max_num_sequences: Optional[int] = None,
        global_seed: int = DEFAULT_SAMPLING_SEED,
    ):
        self._global_seed = global_seed
        # Fixed-size arrays are maintained when ``max_num_sequences`` is given
        # (TorchSampler) for O(1) slot indexing; dynamic dict storage is used
        # when the slot pool size is unbounded/deferred (SpecMetadata).
        self._max_num_sequences = max_num_sequences
        if max_num_sequences is not None:
            self._seeds = torch.full((max_num_sequences,), global_seed, dtype=torch.int64)
            self._offsets = torch.zeros((max_num_sequences,), dtype=torch.int64)
            self._slot_owner: list[Optional[int]] = [None] * max_num_sequences
            self._slot_seeded: list[bool] = [False] * max_num_sequences
            self._dyn_seeds: dict[int, int] = {}
            self._dyn_offsets: dict[int, int] = {}
            self._dyn_slot_owner: dict[int, int] = {}
        else:
            self._seeds = torch.empty((0,), dtype=torch.int64)
            self._offsets = torch.empty((0,), dtype=torch.int64)
            self._slot_owner = []
            self._slot_seeded = []
            self._dyn_seeds = {}
            self._dyn_offsets = {}
            self._dyn_slot_owner = {}
        # Next offset handed out by the shared unseeded counter.
        self._unseeded_offset = UNSEEDED_OFFSET_BASE

    def _reset_slot_if_new(
        self,
        seq_slot: int,
        request_id: int,
        seed: Optional[int],
        initial_offset: int,
    ) -> None:
        is_seeded = seed is not None
        if self._max_num_sequences is not None:
            owner_matches = self._slot_owner[seq_slot] == request_id
            seeded_matches = self._slot_seeded[seq_slot] == is_seeded
            seed_matches = (not is_seeded) or int(self._seeds[seq_slot]) == seed
            if not (owner_matches and seeded_matches and seed_matches):
                self._slot_owner[seq_slot] = request_id
                self._seeds[seq_slot] = self._global_seed if seed is None else seed
                self._offsets[seq_slot] = 0 if seed is None else initial_offset
                self._slot_seeded[seq_slot] = is_seeded
            return
        owner_matches = self._dyn_slot_owner.get(seq_slot) == request_id
        current_seed = self._dyn_seeds.get(seq_slot)
        if not (owner_matches and current_seed == seed):
            self._dyn_slot_owner[seq_slot] = request_id
            if seed is None:
                self._dyn_seeds.pop(seq_slot, None)
                self._dyn_offsets.pop(seq_slot, None)
            else:
                self._dyn_seeds[seq_slot] = seed
                self._dyn_offsets[seq_slot] = initial_offset

    def observe(self, requests: Sequence[LlmRequest]) -> None:
        """Seed any slot whose occupant changed.

        Called at the top of each sampling step rather than at slot-allocation
        time, which keeps this state owned entirely by the sampler. Setting the
        offset on ownership change is what makes a seeded request's stream
        start from its own sequence position instead of wherever the slot's
        previous occupant left off. The request has not sampled on this slot
        yet, so its stream starts at the position of the next token it
        samples (``_sequence_position``).
        """
        for request in requests:
            seq_slot = request.py_seq_slot
            if seq_slot is None:
                continue
            request_id = request.py_request_id
            if self._max_num_sequences is not None:
                if self._slot_owner[seq_slot] == request_id:
                    continue
            elif self._dyn_slot_owner.get(seq_slot) == request_id:
                continue
            seed = request_random_seed(request)
            initial_offset = 0 if seed is None else _sequence_position(request)
            self._reset_slot_if_new(seq_slot, request_id, seed, initial_offset)

    def take_row_seeds(
        self,
        slots_per_row: list[int],
        *,
        device: torch.device,
    ) -> RequestSeeds:
        """Assign each row of one sampling call its ``(seed, offset)``, and advance.

        ``slots_per_row`` gives the sequence slot of each logits row, already
        expanded per step (a request drawing N tokens this iteration occupies N
        consecutive rows). Every row is given an offset that no earlier row of
        the same stream has used.
        """
        num_rows = len(slots_per_row)
        # Calls without a seeded row are the common case; build them on the
        # device, without a per-row loop or a host-to-device copy.
        if self._max_num_sequences is not None:
            has_seeded = any(map(self._slot_seeded.__getitem__, slots_per_row))
        else:
            has_seeded = bool(self._dyn_seeds) and any(
                slot in self._dyn_seeds for slot in slots_per_row
            )
        if not has_seeded:
            start = self._unseeded_offset
            self._unseeded_offset += num_rows
            return RequestSeeds(
                seed=torch.full((num_rows,), self._global_seed, dtype=torch.int64, device=device),
                offset=torch.arange(start, self._unseeded_offset, dtype=torch.int64, device=device),
            )
        seeds: list[int] = []
        offsets: list[int] = []
        if self._max_num_sequences is not None:
            for slot in slots_per_row:
                if not self._slot_seeded[slot]:
                    seeds.append(self._global_seed)
                    offsets.append(self._unseeded_offset)
                    self._unseeded_offset += 1
                else:
                    seeds.append(int(self._seeds[slot]))
                    offsets.append(int(self._offsets[slot]))
                    self._offsets[slot] += 1
        else:
            for slot in slots_per_row:
                slot_seed = self._dyn_seeds.get(slot)
                if slot_seed is None:
                    seeds.append(self._global_seed)
                    offsets.append(self._unseeded_offset)
                    self._unseeded_offset += 1
                else:
                    seeds.append(slot_seed)
                    off = self._dyn_offsets[slot]
                    offsets.append(off)
                    self._dyn_offsets[slot] = off + 1
        pin = prefer_pinned()
        return RequestSeeds(
            seed=torch.tensor(seeds, dtype=torch.int64, pin_memory=pin).to(
                device=device, non_blocking=True
            ),
            offset=torch.tensor(offsets, dtype=torch.int64, pin_memory=pin).to(
                device=device, non_blocking=True
            ),
        )

    def take_request_windows(
        self,
        requests: Sequence[LlmRequest],
        *,
        window_size: int,
        user_seeds: Optional[Sequence[Optional[int]]] = None,
    ) -> tuple[list[int], list[int]]:
        """Assign each request a fresh ``(seed, offset_base)`` window and advance.

        Used by one-model speculative decoding, where one sampling pass draws
        multiple rows per request (target rows, draft steps, acceptance kernel)
        laid out inside ``[offset_base, offset_base + window_size)``.

        - A seeded request (``seed is not None`` and ``py_seq_slot is not
          None``) draws from its own slot counter starting at 0 when the slot's
          owner changes, advancing by ``window_size`` per pass.
        - An unseeded request or a dummy/padding request (``py_seq_slot is
          None``) uses ``global_seed`` and draws from the shared unseeded
          counter, advancing by ``window_size`` so windows never overlap even
          across varying ``window_size`` values.

        Args:
            requests: Batch requests in execution order.
            window_size: Number of Philox offsets reserved for each request
                this pass (must be positive).
            user_seeds: Optional pre-resolved per-request seeds matching
                ``requests`` (``None`` entries denote unseeded requests). When
                omitted, resolved via :func:`request_random_seed`.

        Returns:
            ``(seeds, offsets)`` lists of int64 values, one entry per request.
        """
        assert window_size > 0, f"window_size must be positive, got {window_size}"
        resolved_seeds: Sequence[Optional[int]] = (
            user_seeds
            if user_seeds is not None
            else [request_random_seed(request) for request in requests]
        )
        seeds_out: list[int] = []
        offsets_out: list[int] = []
        for request, seed in zip(requests, resolved_seeds, strict=True):
            seq_slot = request.py_seq_slot
            # Dummy/padding requests (no slot) never have their output kept;
            # route them through the shared unseeded counter so they never
            # perturb a real slot's stream.
            if seed is not None and seq_slot is not None:
                self._reset_slot_if_new(seq_slot, request.py_request_id, seed, initial_offset=0)
                if self._max_num_sequences is not None:
                    off = int(self._offsets[seq_slot])
                    self._offsets[seq_slot] = off + window_size
                    slot_seed = int(self._seeds[seq_slot])
                else:
                    off = self._dyn_offsets[seq_slot]
                    self._dyn_offsets[seq_slot] = off + window_size
                    slot_seed = self._dyn_seeds[seq_slot]
                seeds_out.append(slot_seed)
                offsets_out.append(off)
            else:
                if seq_slot is not None:
                    self._reset_slot_if_new(seq_slot, request.py_request_id, None, initial_offset=0)
                off = self._unseeded_offset
                self._unseeded_offset = off + window_size
                seeds_out.append(self._global_seed)
                offsets_out.append(off)
        return seeds_out, offsets_out

    def snapshot_state(self) -> tuple[int, dict[int, tuple[int, int, int]]]:
        """Return an immutable snapshot of ``(unseeded_offset, per_slot_state)`` for testing."""
        if self._max_num_sequences is not None:
            per_slot = {
                slot: (owner, int(self._seeds[slot]), int(self._offsets[slot]))
                for slot, owner in enumerate(self._slot_owner)
                if owner is not None and self._slot_seeded[slot]
            }
        else:
            per_slot = {
                slot: (self._dyn_slot_owner[slot], seed, self._dyn_offsets[slot])
                for slot, seed in self._dyn_seeds.items()
            }
        return self._unseeded_offset, per_slot

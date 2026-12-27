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
"""Per-slot state for text watermarking, shared by ``TorchSampler`` and one-model speculation.

A watermarked token is a keyed Gumbel-max draw whose randomness depends on the secret key
and the preceding ``context_width`` tokens (see ``tensorrt_llm.watermark``). The sampler
therefore needs, for every sequence slot, those preceding tokens on the device: under the
overlap scheduler the host-side token lists lag the device, and CUDA graphs cannot read
host state.

``WatermarkHandler`` keeps, per sequence slot:

* ``tail``: the last ``context_width`` tokens, initialised from the request's tokens when
  the slot gets a new occupant and advanced on the device from the tokens that were
  actually committed;
* a ring of the seeds of recent contexts, used to send a repeated context back to ordinary
  sampling (``deduplicate_contexts="single_turn"``); with ``"all"`` the ring starts out holding
  the contexts of the prompt, and the first ``context_width`` generated tokens of every request
  stay unwatermarked (a per-slot countdown, ``skip``).

A sampling step covers a *window* of positions per request: one position for plain
sampling, ``1 + k`` positions when ``k`` draft tokens are verified together. Position ``j``
of a window sees the context ``tail ++ drafts[:j]``. Verification accepts a draft only when
the target's own sample equals it, so the context of every position that is committed equals
the committed prefix and the output matches what non-speculative decoding would produce.

With ``algorithm="gumbel_dual_key"`` and ``alpha > 0`` an ordinary decoding position is drawn under
the second key with probability ``alpha`` (and under the first key otherwise). The choice is the
Philox stream of the request's routing seed (see :func:`route_seed`) at the position's index in the
request's output, also for a request that arrives with tokens already generated or moves to another
slot. It does not depend on the batch, the speculation depth or the TP rank, and a request with a
seed reproduces it.

:meth:`WatermarkHandler.plan` and :meth:`WatermarkHandler.commit` use static shapes and no
host synchronization, so they can be captured in a CUDA graph.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional

import torch

from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger
from tensorrt_llm.watermark.prf import (
    PAD_TOKEN,
    context_seeds_torch,
    philox_uniform_torch,
    route_seed,
    secondary_key,
)
from tensorrt_llm.watermark.state_kernels import commit_windows, plan_draft, plan_windows
from tensorrt_llm.watermark.step_kernel import StepScratch, watermark_step

from ..llm_request import LlmRequest
from .sampler_common import request_random_seed, slot_owner_ref

if TYPE_CHECKING:
    from tensorrt_llm.watermark.config import WatermarkConfig

__all__ = [
    "WatermarkHandler",
    "WatermarkRows",
    "WatermarkSpecState",
    "request_carries_watermark",
    "request_wants_watermark",
]


# Upper bound on the repeat ring of one handler (8 bytes per position per sequence slot). A
# longer history is narrowed to fit: repeats farther apart than the narrowed window are then
# drawn under the key like any other position, which weakens the signal a little but cannot
# create false positives. The floor of `_MIN_RING_SIZE` positions can exceed the budget only for
# an unrealistic number of slots.
MAX_RING_BYTES = 512 << 20
_MIN_RING_SIZE = 1024


def request_wants_watermark(config: "Optional[WatermarkConfig]", request: LlmRequest) -> bool:
    """Whether ``request`` asks for (or is forced into) a watermark, ignoring its sampling mode.

    ``SamplingParams.watermarking`` is None or True to request one and False to opt out; an
    opt-out is ignored when the engine sets ``allow_request_opt_out=False``.
    """
    if config is None:
        return False
    if getattr(request, "py_watermarking", None) is False:
        return not config.allow_request_opt_out
    return True


def request_carries_watermark(config: "Optional[WatermarkConfig]", request: LlmRequest) -> bool:
    """Whether ``request`` is eligible for a watermark: the one rule every path uses.

    The engine has a ``watermark_config``, the request has not opted out (or opting out is
    disallowed), and it samples (greedy and beam-search requests cannot carry a watermark).
    Eligible requests are watermarked only at the positions that take the keyed draw: a context
    that repeats (``deduplicate_contexts``), the first ``context_width`` tokens under ``"all"`` and
    the accepted drafts of target-only rejection sampling fall back to ordinary sampling.
    """
    # Imported here: the sampling resolution module imports the sampler package.
    from .sampling_resolution import SamplingMode, request_row_params

    return (
        request_wants_watermark(config, request)
        and request_row_params(request).mode is SamplingMode.SAMPLING
    )


def _signed64(value: int) -> int:
    """``value`` in ``[0, 2**64)`` as the int64 with the same bit pattern."""
    return value - (1 << 64) if value >= (1 << 63) else value


@dataclass
class WatermarkRows:
    """Seeds and masks for the windows of one sampling call (``B`` requests, ``K1`` positions)."""

    slots: torch.Tensor  # [B] int64 sequence slots
    enabled: torch.Tensor  # [B] bool, requests whose window carries a watermark
    seeds: torch.Tensor  # [B, K1] int64
    active: torch.Tensor  # [B, K1] bool, positions that take the keyed draw
    # Snapshot of the state the window started from; only the reference implementation
    # (``plan_reference`` / ``commit_reference``) needs it.
    tail: Optional[torch.Tensor] = None  # [B, context_width] int64
    count: Optional[torch.Tensor] = None  # [B] int64
    # Seeds of the second key, for the tokens that follow a rejection (dual-key watermarking
    # with rejection sampling); equal to ``seeds`` when there is a single key.
    seeds_secondary: Optional[torch.Tensor] = None
    # With dual-key routing: the seed each position is drawn with (first or second key). ``seeds``
    # remains the first key's, which identifies the context for the repeat check.
    draw_seeds: Optional[torch.Tensor] = None  # [B, K1] int64
    skip: Optional[torch.Tensor] = None  # [B] int64, reference path only (``"all"`` scope)


def _route_stream(request: LlmRequest, seed: Optional[int]) -> int:
    """Identity of the request's routing stream, see :func:`route_seed`.

    Without a seed it is the request id, which is unique to the request and the same on every rank,
    and does not change when the request moves to another slot after a preemption. With a seed it
    is the index of the request among the candidates (``n > 1``) of one user request, which the
    candidates' consecutive ids give, so that candidates sharing a seed still route differently.
    """
    if seed is None:
        return request.py_request_id
    if getattr(request, "is_child", False):
        return request.py_request_id - request.parent_request_id
    return 0


class WatermarkHandler:
    def __init__(
        self,
        config: "WatermarkConfig",
        *,
        max_num_sequences: int,
        max_seq_len: int,
        device: str | torch.device = "cuda",
        route_alpha: Optional[float] = None,
    ):
        """
        Args:
            route_alpha: probability that an ordinary decoding position is drawn under the second
                key. Defaults to ``config.alpha`` for the dual-key algorithm; one-model speculation
                with rejection sampling passes 0, because the speculative protocol picks the key.
        """
        self.config = config
        self._device = torch.device(device)
        self._secondary_key = (
            secondary_key(config.key) if config.algorithm == "gumbel_dual_key" else config.key
        )
        num_rows = max_num_sequences + 1  # the extra row is the scratch slot of padding requests
        width = config.context_width
        self._dual = self._secondary_key != config.key
        if route_alpha is None:
            route_alpha = config.alpha if self._dual else 0.0
        self._alpha = float(route_alpha) if self._dual else 0.0
        self._route = self._alpha > 0.0
        # Per slot, set when it gets a new occupant: the seed of the routing stream and the offset
        # from the committed count to the index of the next token in the request's output.
        self._route_state = (
            torch.zeros((num_rows, 2), dtype=torch.int64, device=device) if self._route else None
        )
        self._keys = torch.tensor(
            [_signed64(config.key), _signed64(self._secondary_key)],
            dtype=torch.int64,
            device=device,
        )
        self._ones = torch.ones(max_num_sequences + 1, dtype=torch.int64, device=device)
        self._step_scratch = StepScratch(num_rows, self._device)
        self._begin_cache: Optional[tuple] = None
        self._tail = torch.full((num_rows, width), PAD_TOKEN, dtype=torch.int64, device=device)
        self._dedupe = config.deduplicate_contexts != "none"
        self._all = config.deduplicate_contexts == "all"
        history = config.deduplicate_contexts_max_history
        self._ring_size = max_seq_len if history is None else min(history, max_seq_len)
        if self._dedupe:
            fits = max(MAX_RING_BYTES // (8 * num_rows) - 1, _MIN_RING_SIZE)
            if self._ring_size > fits:
                logger.warning(
                    f"The watermark repeat history of {self._ring_size} positions per sequence "
                    f"slot would need more than {MAX_RING_BYTES >> 20} MiB for {num_rows} slots; "
                    f"narrowing it to {fits} positions. Detection keeps working, with slightly "
                    "less signal on outputs longer than that. Set "
                    "deduplicate_contexts_max_history to a smaller value to silence this warning."
                )
                self._ring_size = fits
            # One trash column past the ring takes the writes of positions that were not committed.
            self._ring = torch.zeros(
                (num_rows, self._ring_size + 1), dtype=torch.int64, device=device
            )
            self._ring_arange = torch.arange(self._ring_size, device=device)
        self._count = torch.zeros(num_rows, dtype=torch.int64, device=device)
        # Generated tokens each slot still leaves unwatermarked (``"all"`` scope only).
        self._skip = torch.zeros(num_rows, dtype=torch.int64, device=device) if self._all else None
        self._width_arange = torch.arange(width, device=device)
        # The request object that last took each slot. Compared by identity, not by request id:
        # warmup dummy requests reuse the ids that real requests are given later.
        self._slot_owner: list[Optional[Callable[[], Optional[LlmRequest]]]] = [None] * num_rows
        self._slot_enabled: list[bool] = [False] * num_rows
        # Whether the slot's sampling params filter nothing but the temperature (no top-k, top-p
        # or min-p), so its keyed draw can run on the logits without forming probabilities.
        self._slot_neutral: list[bool] = [False] * num_rows

    def requested(self, request: LlmRequest) -> bool:
        return request_wants_watermark(self.config, request)

    def observe(
        self,
        requests: list[LlmRequest],
        is_sampling: Optional[Callable[[LlmRequest], bool]] = None,
        is_neutral: Optional[Callable[[LlmRequest], bool]] = None,
    ) -> None:
        """Reset the state of every slot whose occupant changed.

        Called on the host before the sampling step, with the requests that will sample in it.
        A new occupant's context window starts as the last ``context_width`` tokens it holds,
        which is the prompt (plus any first token a disaggregated context worker already
        produced). Eligibility is :func:`request_carries_watermark`; ``is_sampling`` replaces its
        sampling-mode test, for callers that already hold the resolved modes.
        """
        width = self.config.context_width
        new_slots: list[int] = []
        new_tails: list[list[int]] = []
        new_routes: list[tuple[int, int]] = []
        prefills: list[tuple[int, Optional[torch.Tensor], int]] = []
        for request in requests:
            slot = request.py_seq_slot
            if slot is None:
                continue
            owner = self._slot_owner[slot]
            if owner is not None and owner() is request:
                continue
            self._slot_owner[slot] = slot_owner_ref(request)
            if is_sampling is None:
                enabled = request_carries_watermark(self.config, request)
            else:
                enabled = self.requested(request) and is_sampling(request)
            if self.requested(request) and not enabled:
                logger.warning_once(
                    "A request asked for a text watermark but samples greedily or with beam "
                    "search, which cannot carry one; it is generated without a watermark.",
                    key="watermark_request_not_eligible",
                )
            self._slot_enabled[slot] = enabled
            self._slot_neutral[slot] = enabled and is_neutral is not None and is_neutral(request)
            if not enabled:
                continue
            # The native request stores tokens in C++. Copy just the tail and any
            # generated history needed to rebuild the repeat ring after a resume.
            get_count = getattr(request, "get_num_tokens", None)
            get_range = getattr(request, "get_tokens_range", None)
            if get_count is None or get_range is None:
                # Lightweight request implementations may expose only get_tokens.
                tokens = request.get_tokens(0)
                total = len(tokens)
            else:
                tokens = None
                total = get_count(0)
            # A recompute preemption grows the prompt but leaves orig_prompt_len intact.
            prompt_len = getattr(request, "orig_prompt_len", None)
            generated = total - prompt_len if prompt_len is not None else 0
            # Full contexts before the next position, bounded by the retained history.
            # Single-turn deduplication only records previously generated positions.
            num_contexts = 0
            if self._dedupe:
                available = max(total - width, 0)
                if not self._all:
                    available = min(available, max(generated, 0))
                num_contexts = min(available, self._ring_size)
            begin = max(total - width - num_contexts, 0)
            recent = tokens[begin:] if tokens is not None else get_range(0, begin, total)
            tail = recent[-width:]
            new_slots.append(slot)
            new_tails.append([PAD_TOKEN] * (width - len(tail)) + list(tail))
            if num_contexts or self._all:
                # The batched reset below already clears the count for empty histories.
                history = torch.tensor(recent, dtype=torch.int64) if num_contexts else None
                prefills.append((slot, history, max(width - generated, 0)))
            if self._route:
                seed = request_random_seed(request)
                # The committed count starts at `num_contexts`, so this offset makes the routing
                # index the token's index in the output, also for a resumed request.
                new_routes.append(
                    (route_seed(seed, _route_stream(request, seed)), generated - num_contexts)
                )
        if not new_slots:
            return
        pin = prefer_pinned()
        slots = torch.tensor(new_slots, dtype=torch.int64, pin_memory=pin).to(
            self._device, non_blocking=True
        )
        tails = torch.tensor(new_tails, dtype=torch.int64, pin_memory=pin).to(
            self._device, non_blocking=True
        )
        self._tail.index_copy_(0, slots, tails)
        self._count.index_fill_(0, slots, 0)
        if self._route:
            routes = torch.tensor(new_routes, dtype=torch.int64, pin_memory=pin).to(
                self._device, non_blocking=True
            )
            self._route_state.index_copy_(0, slots, routes)
        for slot, recent, skip in prefills:
            if recent is not None:
                recent = recent.to(self._device, non_blocking=True)
                num_contexts = recent.shape[0] - width
                windows = recent.unfold(0, width, 1)[:num_contexts]
                self._ring[slot, :num_contexts] = context_seeds_torch(self.config.key, windows)
                self._count[slot] = num_contexts
            if self._all:
                self._skip[slot] = skip

    def is_enabled(self, slot: int) -> bool:
        return self._slot_enabled[slot]

    def plan(
        self,
        slots: torch.Tensor,
        enabled: torch.Tensor,
        drafts: Optional[torch.Tensor] = None,
    ) -> WatermarkRows:
        """Seeds for the windows of ``B`` requests. Device-only; safe to capture in a graph.

        Args:
            slots: ``[B]`` int64 sequence slots (padding requests use the scratch slot).
            enabled: ``[B]`` bool, whether each request carries a watermark in this step.
            drafts: optional ``[B, k]`` draft tokens being verified; the window then has
                ``k + 1`` positions, otherwise one. Position ``j`` sees the last
                ``context_width`` tokens of ``tail ++ drafts[:j]``.
        """
        seeds, seeds_secondary, active, draw_seeds = plan_windows(
            slots,
            enabled,
            self._tail,
            self._count,
            self._ring if self._dedupe else None,
            self._ring_size,
            self._keys,
            self._dual,
            drafts,
            self._skip,
            self._route_state,
            self._alpha,
        )
        return WatermarkRows(
            slots=slots,
            enabled=enabled,
            seeds=seeds,
            active=active,
            seeds_secondary=seeds if seeds_secondary is None else seeds_secondary,
            draw_seeds=draw_seeds,
        )

    def plan_reference(
        self,
        slots: torch.Tensor,
        enabled: torch.Tensor,
        drafts: Optional[torch.Tensor] = None,
    ) -> WatermarkRows:
        """Plain-torch ``plan``: a slow reference the fused kernel is tested against.

        Args:
            slots: ``[B]`` int64 sequence slots (padding requests use the scratch slot).
            enabled: ``[B]`` bool, whether each request carries a watermark in this step.
            drafts: optional ``[B, k]`` draft tokens being verified; the window then has
                ``k + 1`` positions, otherwise one.
        """
        width = self.config.context_width
        batch = slots.shape[0]
        tail = self._tail.index_select(0, slots)
        extended = tail if drafts is None else torch.cat([tail, drafts.to(torch.int64)], dim=1)
        # Position j sees the last `width` tokens of tail ++ drafts[:j], i.e. extended[j : j+width].
        contexts = extended.unfold(1, width, 1)
        num_positions = contexts.shape[1]
        seeds = context_seeds_torch(self.config.key, contexts.reshape(-1, width)).reshape(
            batch, num_positions
        )
        active = enabled.unsqueeze(1).expand(batch, num_positions)
        count = self._count.index_select(0, slots)
        if self._dedupe:
            filled = torch.clamp(count, max=self._ring_size)
            ring = self._ring.index_select(0, slots)[:, : self._ring_size]
            seen = ring.unsqueeze(1) == seeds.unsqueeze(2)
            # Position j of the window sees the last `ring_size` contexts: the j oldest ring
            # entries have expired by then.
            age = (count.view(-1, 1, 1) - 1 - self._ring_arange.view(1, 1, -1)) % self._ring_size
            positions = torch.arange(num_positions, device=age.device).view(1, -1, 1)
            seen &= (self._ring_arange.view(1, 1, -1) < filled.view(-1, 1, 1)) & (
                age <= self._ring_size - 1 - positions
            )
            same = seeds.unsqueeze(2) == seeds.unsqueeze(1)
            distance = positions.view(1, -1, 1) - positions.view(1, 1, -1)
            earlier = (torch.tril(same, diagonal=-1) & (distance <= self._ring_size)).any(dim=2)
            active = active & ~(seen.any(dim=2) | earlier)
        skip = None
        if self._all:
            skip = self._skip.index_select(0, slots)
            active = active & (
                torch.arange(num_positions, device=skip.device).unsqueeze(0) >= skip.unsqueeze(1)
            )
        if self._secondary_key == self.config.key:
            seeds_secondary = seeds
        else:
            seeds_secondary = context_seeds_torch(
                self._secondary_key, contexts.reshape(-1, width)
            ).reshape(batch, num_positions)
        draw_seeds = None
        if self._route:
            route = self._route_state.index_select(0, slots)
            index = (count + route[:, 1]).unsqueeze(1) + torch.arange(
                num_positions, device=count.device
            )
            uniform = philox_uniform_torch(route[:, 0], index)
            draw_seeds = torch.where(uniform < self._alpha, seeds_secondary, seeds)
        return WatermarkRows(
            slots=slots,
            enabled=enabled,
            tail=tail,
            count=count,
            seeds=seeds,
            active=active,
            seeds_secondary=seeds_secondary,
            draw_seeds=draw_seeds,
            skip=skip,
        )

    def plan_draft_step(
        self,
        slots: torch.Tensor,
        enabled: torch.Tensor,
        prior_drafts: torch.Tensor,
        prior_seeds: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Seeds and activity of the next draft token of each request. Device-only.

        The draft continues from the state :meth:`commit` left behind, so its context is the
        committed tail followed by the drafts already produced in this step.

        Args:
            prior_drafts: ``[B, i]`` target-vocabulary ids of the ``i`` drafts produced so far.
            prior_seeds: ``[B, i]`` the seeds those drafts were drawn with.

        Returns:
            ``(seeds [B], active [B])``.
        """
        # The kernel unrolls the prefix and reads unit-stride draft IDs. The views
        # into the slot buffers can have a larger row stride than the prefix length.
        if (
            slots.is_cuda
            and slots.device == self._tail.device == enabled.device
            and slots.device == prior_drafts.device == prior_seeds.device
            and slots.dtype in (torch.int32, torch.int64)
            and enabled.dtype == torch.bool
            and prior_drafts.dtype in (torch.int32, torch.int64)
            and prior_seeds.dtype == torch.int64
            and slots.ndim == 1
            and slots.numel() > 0
            and slots.shape == enabled.shape
            and prior_drafts.ndim == 2
            and prior_drafts.shape == prior_seeds.shape
            and prior_drafts.shape[0] == slots.shape[0]
            and prior_drafts.shape[1] <= 16
            and prior_drafts.stride(1) == 1
            and self._ring_size > 0
        ):
            return plan_draft(
                slots,
                enabled,
                prior_drafts,
                prior_seeds,
                self._tail,
                self._count,
                self._ring if self._dedupe else None,
                self._ring_size,
                self._skip,
                self._keys,
            )
        return self.plan_draft_step_reference(slots, enabled, prior_drafts, prior_seeds)

    def plan_draft_step_reference(
        self,
        slots: torch.Tensor,
        enabled: torch.Tensor,
        prior_drafts: torch.Tensor,
        prior_seeds: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Plan the next draft with PyTorch for CPU and other unsupported layouts."""
        width = self.config.context_width
        tail = self._tail.index_select(0, slots)
        extended = torch.cat([tail, prior_drafts.to(torch.int64)], dim=1)
        seeds = context_seeds_torch(self.config.key, extended[:, -width:])
        active = enabled
        if self._dedupe:
            filled = torch.clamp(self._count.index_select(0, slots), max=self._ring_size)
            ring = self._ring.index_select(0, slots)[:, : self._ring_size]
            seen = ring == seeds.unsqueeze(1)
            recorded = self._count.index_select(0, slots)
            num_prior = prior_drafts.shape[1]
            # The draft is position `num_prior` of the step: that many oldest entries have expired.
            age = (recorded.unsqueeze(1) - 1 - self._ring_arange.unsqueeze(0)) % self._ring_size
            seen &= (self._ring_arange.unsqueeze(0) < filled.unsqueeze(1)) & (
                age <= self._ring_size - 1 - num_prior
            )
            prior_distance = num_prior - torch.arange(num_prior, device=seeds.device)
            earlier = (
                (prior_seeds == seeds.unsqueeze(1)) & (prior_distance <= self._ring_size)
            ).any(dim=1)
            active = active & ~(seen.any(dim=1) | earlier)
        if self._all:
            active = active & (self._skip.index_select(0, slots) <= prior_drafts.shape[1])
        return seeds, active

    def commit(
        self,
        rows: WatermarkRows,
        accepted_tokens: torch.Tensor,
        num_accepted: Optional[torch.Tensor] = None,
    ) -> None:
        """Advance each window's state by the tokens that were committed.

        Args:
            accepted_tokens: ``[B, K1]`` (or ``[B]`` for one position) tokens of the window;
                only the first ``num_accepted`` of each row count.
            num_accepted: ``[B]`` committed tokens per request; defaults to one.
        """
        if accepted_tokens.dim() == 1:
            accepted_tokens = accepted_tokens.unsqueeze(1)
        batch = rows.seeds.shape[0]
        if num_accepted is None:
            num_accepted = self._ones[:batch]
        commit_windows(
            rows.slots,
            rows.enabled,
            accepted_tokens,
            num_accepted,
            rows.seeds,
            self._tail,
            self._count,
            self._ring if self._dedupe else None,
            self._ring_size,
            self._skip,
        )

    def commit_reference(
        self,
        rows: WatermarkRows,
        accepted_tokens: torch.Tensor,
        num_accepted: Optional[torch.Tensor] = None,
    ) -> None:
        """Plain-torch ``commit``: a slow reference the fused kernel is tested against.

        Args:
            accepted_tokens: ``[B, K1]`` (or ``[B]`` for one position) tokens of the window;
                only the first ``num_accepted`` of each row count.
            num_accepted: ``[B]`` committed tokens per request; defaults to one.
        """
        if accepted_tokens.dim() == 1:
            accepted_tokens = accepted_tokens.unsqueeze(1)
        batch, num_positions = rows.seeds.shape
        if num_accepted is None:
            num_accepted = torch.ones(batch, dtype=torch.int64, device=accepted_tokens.device)
        # A request without a watermark leaves its slot untouched.
        committed = num_accepted.to(torch.int64) * rows.enabled.to(torch.int64)
        positions = torch.arange(num_positions, device=committed.device)
        if self._dedupe:
            target = (rows.count.unsqueeze(1) + positions) % self._ring_size
            target = torch.where(
                positions.unsqueeze(0) < committed.unsqueeze(1), target, self._ring_size
            )
            self._ring.index_put_(
                (rows.slots.unsqueeze(1).expand(batch, num_positions), target), rows.seeds
            )
        self._count.index_put_((rows.slots,), rows.count + committed)
        if self._all:
            self._skip.index_put_((rows.slots,), torch.clamp(rows.skip - committed, min=0))
        # New tail = the last `width` tokens of (old tail ++ the committed tokens).
        history = torch.cat([rows.tail, accepted_tokens.to(torch.int64)], dim=1)
        advanced = history.gather(1, committed.unsqueeze(1) + self._width_arange)
        self._tail.index_copy_(0, rows.slots, advanced)

    def begin(self, slots_per_row: list[int]) -> Optional[WatermarkRows]:
        """Host entry for plain sampling: one position per row, rows on distinct slots.

        Returns None when no row carries a watermark.
        """
        flags = tuple(self._slot_enabled[slot] for slot in slots_per_row)
        if not any(flags):
            return None
        # A steady decode batch repeats the same rows step after step: reuse its device tensors.
        key = (tuple(slots_per_row), flags)
        if self._begin_cache is not None and self._begin_cache[0] == key:
            slots, enabled = self._begin_cache[1], self._begin_cache[2]
        else:
            pin = prefer_pinned()
            slots = torch.tensor(slots_per_row, dtype=torch.int64, pin_memory=pin).to(
                self._device, non_blocking=True
            )
            enabled = torch.tensor(flags, dtype=torch.bool, pin_memory=pin).to(
                self._device, non_blocking=True
            )
            self._begin_cache = (key, slots, enabled)
        return self.plan(slots, enabled)

    def step_inputs(self, slots_per_row: list[int]) -> Optional[tuple]:
        """Host entry for the fused decode step: ``(slots, enabled, all_enabled, all_neutral)``.

        ``slots`` and ``enabled`` are device tensors (reused while the batch repeats);
        ``all_enabled`` and ``all_neutral`` say whether every row carries a watermark and
        whether every such row filters nothing but its temperature. None when no row carries
        a watermark.
        """
        flags = tuple(self._slot_enabled[slot] for slot in slots_per_row)
        if not any(flags):
            return None
        key = (tuple(slots_per_row), flags)
        if self._begin_cache is not None and self._begin_cache[0] == key:
            slots, enabled = self._begin_cache[1], self._begin_cache[2]
        else:
            pin = prefer_pinned()
            slots = torch.tensor(slots_per_row, dtype=torch.int64, pin_memory=pin).to(
                self._device, non_blocking=True
            )
            enabled = torch.tensor(flags, dtype=torch.bool, pin_memory=pin).to(
                self._device, non_blocking=True
            )
            self._begin_cache = (key, slots, enabled)
        all_neutral = all(
            self._slot_neutral[slot] for slot, flag in zip(slots_per_row, flags) if flag
        )
        return slots, enabled, all(flags), all_neutral

    @property
    def needs_fallback_token(self) -> bool:
        """Whether a watermarked row can fall back to the ordinary sampler's token."""
        return self._dedupe

    def sample_step(
        self,
        values: torch.Tensor,
        temperature: Optional[torch.Tensor],
        slots: torch.Tensor,
        enabled: torch.Tensor,
        fallback: Optional[torch.Tensor],
        *,
        from_probs: bool,
    ) -> torch.Tensor:
        """Plan, draw and commit one plain decode step in a single launch. Device-only."""
        return watermark_step(
            values,
            temperature,
            slots,
            enabled,
            fallback,
            self._tail,
            self._count,
            self._ring if self._dedupe else None,
            self._ring_size,
            self._keys,
            self._step_scratch,
            from_probs=from_probs,
            skip=self._skip,
            route_state=self._route_state,
            alpha=self._alpha,
        )


@dataclass
class WatermarkSpecState:
    """What one-model speculative decoding keeps of the watermark, per engine.

    Created with the deploy-time settings; ``prepare`` allocates the device state once the
    slot pool is known.

    Attributes:
        config: The engine's watermark configuration.
        max_seq_len: Sizes the per-slot context state.
        handler: Per-slot context state and the keyed sampling steps.
        enabled: ``[max_num_requests]`` bool, rewritten every step: the requests whose tokens
            carry a watermark in it (sampling, not greedy, not opted out, and sampling a token
            this step).
        keys_drafts: Whether draft tokens are drawn under the watermark key. Only dual-key
            watermarking with rejection sampling does: the draft token must come from the
            draft distribution under one key and the token after the accepted prefix from the
            target under another, which keeps rejection sampling exact.
        drafts: With ``keys_drafts``, the drafts of the current step as target-vocabulary ids,
            ``[max_num_requests, max_draft_len]`` int64.
        draft_seeds: With ``keys_drafts``, the seeds the drafts were drawn with (same shape as
            ``drafts``), so that the next draft token continues from the right context.
    """

    config: "WatermarkConfig"
    max_seq_len: int = 0
    handler: Optional[WatermarkHandler] = None
    enabled: Optional[torch.Tensor] = None
    keys_drafts: bool = False
    drafts: Optional[torch.Tensor] = None
    draft_seeds: Optional[torch.Tensor] = None

    @property
    def ready(self) -> bool:
        return self.handler is not None

    def prepare(
        self,
        *,
        num_slots: int,
        max_num_requests: int,
        max_draft_len: int,
        use_rejection_sampling: bool,
        device: str = "cuda",
    ) -> None:
        """Allocate the device state. Idempotent; a no-op without slots."""
        if self.ready or num_slots <= 0:
            return
        self.keys_drafts = self.config.algorithm == "gumbel_dual_key" and use_rejection_sampling
        self.handler = WatermarkHandler(
            self.config,
            max_num_sequences=num_slots,
            max_seq_len=self.max_seq_len or 1 << 20,
            device=device,
            # With rejection sampling the speculative protocol picks the key of each token.
            route_alpha=0.0 if use_rejection_sampling else None,
        )
        self.enabled = torch.zeros(max_num_requests, dtype=torch.bool, device=device)
        if self.keys_drafts:
            self.drafts = torch.zeros(
                (max_num_requests, max(max_draft_len, 1)), dtype=torch.int64, device=device
            )
            self.draft_seeds = torch.zeros_like(self.drafts)

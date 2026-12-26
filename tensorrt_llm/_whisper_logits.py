# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence
from typing import Dict, List, Optional, Tuple

import torch

from .sampling_params import LogitsProcessor


class _WhisperSuppressTokensLogitsProcessor(LogitsProcessor):
    """Apply Whisper suppress-token lists from the HF generation config.

    ``suppress_token_ids`` are masked at every generation step;
    ``begin_suppress_token_ids`` only when sampling the first token after the
    decoder prompt. The first sampler callback for each request consumes the
    beginning-only mask, even when overlap scheduling repeats the host history.
    """

    # v1.3 workers unpickle this callback via its legacy import path.
    __module__ = "tensorrt_llm.llmapi.llm"

    # Cap tracked request ids so a reused processor cannot grow unboundedly.
    _MAX_TRACKED_REQUESTS = 16384

    def __init__(
        self, *, suppress_token_ids: Sequence[int], begin_suppress_token_ids: Sequence[int]
    ) -> None:
        # Read-only tuples: the device index caches below are keyed on device
        # alone, which is only sound if the ids they were built from cannot
        # change. Exposing them through properties with no setter makes both
        # in-place mutation and rebinding fail loudly instead of silently
        # leaving the caches masking a stale set of tokens.
        self._suppress_token_ids = tuple(int(t) for t in suppress_token_ids or [])
        self._begin_suppress_token_ids = tuple(int(t) for t in begin_suppress_token_ids or [])
        self._begin_fired: dict[int, None] = {}
        self._reset_index_caches()

    @property
    def suppress_token_ids(self) -> Tuple[int, ...]:
        """Tokens masked at every generation step."""
        return self._suppress_token_ids

    @property
    def begin_suppress_token_ids(self) -> Tuple[int, ...]:
        """Tokens masked only when sampling the first token after the prompt."""
        return self._begin_suppress_token_ids

    def _reset_index_caches(self) -> None:
        # Indexing logits with a Python sequence rebuilds a CPU index tensor and
        # blocking-copies it to the device on every call - once per request per
        # decode step - which serializes the decode loop. Cache the index as a
        # device tensor instead; one entry per device the processor is used on.
        self._suppress_idx: Dict[torch.device, torch.Tensor] = {}
        self._begin_suppress_idx: Dict[torch.device, torch.Tensor] = {}

    def __getstate__(self) -> dict[str, object]:
        # The index caches are derived device state, not configuration. This
        # object is reachable from SamplingParams.logits_processor, which callers
        # deep-copy per request (evaluate/interface.py), so carrying them along
        # would give every copy its own device allocation and make a warmed
        # processor expensive to copy and impossible to unpickle off-device.
        state = self.__dict__.copy()
        state.pop("_suppress_idx", None)
        state.pop("_begin_suppress_idx", None)
        state.pop("_begin_fired", None)
        state["_prompt_len_by_req"] = dict.fromkeys(self._begin_fired)
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        fired = state.pop("_prompt_len_by_req", {})
        self.__dict__.update(state)
        self._begin_fired = dict.fromkeys(fired) if isinstance(fired, dict) else {}
        while len(self._begin_fired) > self._MAX_TRACKED_REQUESTS:
            self._begin_fired.pop(next(iter(self._begin_fired)))
        self._reset_index_caches()

    @staticmethod
    def _cached_index(
        cache: Dict[torch.device, torch.Tensor], token_ids: Tuple[int, ...], device: torch.device
    ) -> torch.Tensor:
        index = cache.get(device)
        if index is None:
            # setdefault publishes atomically: tensor construction releases the
            # GIL, so two threads can race here, and the loser must go on to use
            # the same tensor the winner stored rather than its own copy.
            index = cache.setdefault(
                device, torch.tensor(token_ids, dtype=torch.long, device=device)
            )
        return index

    def __call__(
        self,
        req_id: int,
        logits: torch.Tensor,
        token_ids: List[List[int]],
        stream_ptr: Optional[int],
        client_id: Optional[int],
    ) -> None:
        del client_id
        if stream_ptr is None:
            self._apply(req_id, token_ids, logits)
            return
        with torch.cuda.stream(torch.cuda.ExternalStream(stream_ptr)):
            self._apply(req_id, token_ids, logits)

    def _apply(self, req_id: int, token_ids: List[List[int]], logits: torch.Tensor) -> None:
        apply_begin = bool(self.begin_suppress_token_ids) and req_id not in self._begin_fired
        if apply_begin:
            if len(self._begin_fired) >= self._MAX_TRACKED_REQUESTS:
                self._begin_fired.pop(next(iter(self._begin_fired)))
            self._begin_fired[req_id] = None
        for beam_idx in range(len(token_ids)):
            target = logits
            if logits.dim() > 1 and logits.shape[0] == len(token_ids):
                target = logits[beam_idx]
            if self.suppress_token_ids:
                target.index_fill_(
                    -1,
                    self._cached_index(self._suppress_idx, self.suppress_token_ids, target.device),
                    float("-inf"),
                )
            if apply_begin:
                target.index_fill_(
                    -1,
                    self._cached_index(
                        self._begin_suppress_idx, self.begin_suppress_token_ids, target.device
                    ),
                    float("-inf"),
                )

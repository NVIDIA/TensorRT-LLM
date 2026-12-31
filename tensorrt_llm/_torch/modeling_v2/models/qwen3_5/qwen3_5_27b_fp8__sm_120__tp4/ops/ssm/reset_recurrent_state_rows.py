# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Zero the recurrent-state pool rows of fresh requests.

Wraps the in-tree callable
``tensorrt_llm._torch.modules.mamba.recurrent_state_cache.reset_recurrent_state_rows``
(no ``torch.ops.trtllm`` op exists). One Triton launch,
``_reset_recurrent_state_rows_kernel``; the rest of the callable is shape and stride validation.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modules.mamba import recurrent_state_cache as _recurrent_state_cache

#: One slot of the fp32 recurrent state of a layer: [value heads per rank, V, K].
REC_SHAPE = (12, 128, 128)
#: GDN layers whose states the KV cache manager v2 coalesces into one slot page: a layer's pool view has a
#: slot stride of 48 layers' states.
COALESCED_LAYERS = 48


class ResetRecurrentStateRows(OpWrapper):
    """For each request `i` with `slot = state_indices[i]`: when `has_initial_states[i] == 0` and
    `0 <= slot < recurrent_states.shape[0]`, fill row `slot` of `recurrent_states` with +0.0. Nothing is read
    from the pool.

    Untouched, bitwise: every unnamed slot, every named slot whose flag is nonzero (the row a resumed or
    chunked request keeps), every negative or out-of-range slot (skipped, not clamped), padding between rows,
    both index tensors. A slot named twice is zeroed if any of its entries asks.

    Fusion boundary: the call decides nothing. Computing `has_initial_states`, assigning slots, and slicing
    both vectors to the context prefix are the caller's.

    Returns the pool it was handed, written in place.
    """

    ARCHS = frozenset({Arch.SM_120})

    # spec: slots (pool rows), indices (int32), flags (bool), layout "plain" or "coalesced" (layer 0 of a
    # [slots, layers, ...] allocation).
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="fp32 pool [S, 12, 128, 128], rows of three requests reset",
            spec=dict(
                slots=16,
                indices=(3, 15, 0, 7),
                flags=(False, True, False, False),
                layout="plain",
            ),
        ),
        Cell(
            why="fp32 pool as the cache manager v2 hands it: layer 0 of 48 coalesced per slot",
            spec=dict(
                slots=16,
                indices=(3, 15, 0, 7),
                flags=(False, True, False, False),
                layout="coalesced",
            ),
        ),
    )

    note = """
    Metadata consumed: none. At the call site `state_indices` / `has_initial_states` are the context prefix of
    the step's int32 / bool vectors, and the pool is the layer's view of the cache manager v2's
    `[slots, layers, ...]` allocation, passed unsliced. Certified over the fp32 pool `[S, 12, 128, 128]`,
    plain and as layer 0 of 48 coalesced per slot (the other layers between its rows stay bitwise). The
    convolution pool is not reset here.

    Loud, from the callable itself (ValueError): an empty pool, flag/index shape mismatch, non-contiguous or
    overlapping rows, any CPU tensor.

    Silent, so `is_valid` guards it: both index tensors are read as flat contiguous buffers of
    `state_indices.shape[0]` elements.

    Launch: grid `(num_requests, cdiv(row, 4096))`; ordered on the current stream.
    """

    def __call__(
        self,
        recurrent_states: torch.Tensor,
        state_indices: torch.Tensor,
        has_initial_states: torch.Tensor,
    ) -> torch.Tensor:
        _recurrent_state_cache.reset_recurrent_state_rows(
            recurrent_states, state_indices, has_initial_states
        )
        return recurrent_states

    def reference(
        self,
        recurrent_states: torch.Tensor,
        state_indices: torch.Tensor,
        has_initial_states: torch.Tensor,
    ) -> torch.Tensor:
        """The pool as the call leaves it: clone, zero the rows the rule names."""
        slots = recurrent_states.shape[0]
        rec = recurrent_states.clone()
        for slot, flag in zip(state_indices.tolist(), has_initial_states.tolist()):
            if flag or not 0 <= slot < slots:
                continue
            rec[slot] = 0
        return rec

    def is_valid(
        self,
        recurrent_states: torch.Tensor,
        state_indices: torch.Tensor,
        has_initial_states: torch.Tensor,
    ) -> None:
        assert state_indices.dim() == 1 and state_indices.is_contiguous(), (
            "state_indices must be a contiguous 1-D tensor"
        )
        assert has_initial_states.dim() == 1 and has_initial_states.is_contiguous(), (
            "has_initial_states must be a contiguous 1-D tensor"
        )


reset_recurrent_state_rows = ResetRecurrentStateRows()

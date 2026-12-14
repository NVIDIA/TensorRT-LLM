# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Store the FP32 prefill scan result in the FP16 recurrent-state pool."""

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modules.mamba.replay_selective_state_update import _stochastic_round_fp16x2


@triton.jit
def _store(
    state,
    slots,
    final,
    seed_ptr,
    SLOT_STRIDE: tl.constexpr,
    STATE_SIZE: tl.constexpr,
    PHILOX_ROUNDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offset = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(slots + row).to(tl.int64)
    active = (slot >= 0) & (offset < STATE_SIZE)
    indices = row * STATE_SIZE + offset
    value = tl.load(final + indices, mask=active, other=0)
    seed = tl.load(seed_ptr)
    random_bits = tl.randint(seed, (indices // 2).to(tl.uint32), PHILOX_ROUNDS)
    rounded = _stochastic_round_fp16x2(value, random_bits)
    tl.store(state + slot * SLOT_STRIDE + offset, rounded, mask=active)


def _launch(
    state: torch.Tensor,
    slots: torch.Tensor,
    final: torch.Tensor,
    seed: torch.Tensor,
    philox_rounds: int,
) -> None:
    """Scatter each densely laid out prefill state into its cache slot."""
    state_size = state.numel() // state.shape[0]
    block = 1024
    _store[(slots.numel(), triton.cdiv(state_size, block))](
        state,
        slots,
        final.contiguous(),
        seed,
        state.stride(0),
        state_size,
        philox_rounds,
        block,
    )


class StochasticStateStore(OpWrapper):
    """Publish dense FP32 prefill states into a strided FP16 recurrent pool."""

    ARCHS = frozenset({Arch.SM_100})
    CELLS = (
        Cell(why="scattered slots, negative pad and partial block", spec=dict(size=1056)),
        Cell(
            why="FP16 halfway values, unbiased stochastic rounding",
            spec=dict(size=4096, midpoint=True),
        ),
    )

    def __call__(
        self,
        state: torch.Tensor,
        slots: torch.Tensor,
        final: torch.Tensor,
        seed: torch.Tensor,
        philox_rounds: int,
    ) -> None:
        _launch(state, slots, final, seed, philox_rounds)

    def reference(
        self,
        state: torch.Tensor,
        slots: torch.Tensor,
        final: torch.Tensor,
        seed: torch.Tensor,
        philox_rounds: int,
    ) -> torch.Tensor:
        """Expected pool values before rounding. The test checks both FP16 neighbors
        and the empirical mean for values that are not exactly representable.
        """
        result = state.float()
        active = slots >= 0
        result[slots[active].long()] = final[active]
        return result

    def is_valid(
        self,
        state: torch.Tensor,
        slots: torch.Tensor,
        final: torch.Tensor,
        seed: torch.Tensor,
        philox_rounds: int,
    ) -> None:
        assert state.dtype == torch.float16 and final.dtype == torch.float32
        assert slots.ndim == 1 and slots.is_contiguous()
        assert seed.numel() == 1
        assert state[0].is_contiguous()
        assert final.shape == (slots.numel(), *state.shape[1:])
        live = slots[slots >= 0].tolist()
        assert len(set(live)) == len(live) and all(slot < state.shape[0] for slot in live)


stochastic_state_store = StochasticStateStore()

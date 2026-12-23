# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gather Ultra's carried prefill states directly into the FP32 scan input."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ._gather_initial_state_fp32_kernel import launch_gather_initial_state_fp32

DEP4_STATE_SHAPE = (256, 64, 128)
MAMBA_LAYERS = 48


class GatherInitialStateFp32(OpWrapper):
    """Contiguous FP32 carried states, with positive zero for every fresh row.

    ``pool`` is CUDA FP16/BF16/FP32 ``[slots, heads, head_dim, state]`` with
    arbitrary positive strides. ``indices`` is rank-one CUDA int32/int64;
    ``has_initial_state`` is matching bool/int32/int64 metadata. Both metadata
    tensors may be strided. Nonzero flags carry the selected slot, whose index
    must be in range. A zero flag never reads the pool or its slot index, so a
    fresh row may use a padding index. Inputs are read on each invocation.

    The family-private Triton kernel combines selection, exact FP32 conversion,
    and fresh-row masking in one launch. There is no recurrence or state write.
    """

    ARCHS = frozenset({Arch.SM_100})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="tep4 carried and recycled FP16 slots in a layer-strided pool",
            spec=dict(
                shape=(64, 64, 128),
                slots=3,
                indices=(2, -1),
                initial=(1, 0),
                dtype=torch.float16,
                layout="page",
                index_dtype=torch.int32,
            ),
        ),
        Cell(
            why="dep4 one carried prefix, last slot of a larger FP16 pool",
            spec=dict(
                shape=DEP4_STATE_SHAPE,
                slots=3,
                indices=(2,),
                initial=(1,),
                dtype=torch.float16,
                layout="contiguous",
                index_dtype=torch.int32,
            ),
        ),
        Cell(
            why="dep4 mixed carried/fresh contexts in a layer-strided dirty pool",
            spec=dict(
                shape=DEP4_STATE_SHAPE,
                slots=7,
                indices=(6, -1, 0),
                initial=(1, 0, 1),
                dtype=torch.float16,
                layout="page",
                index_dtype=torch.int64,
            ),
        ),
        Cell(
            why="dep4 all positive pool strides and strided metadata, including duplicate slots",
            spec=dict(
                shape=DEP4_STATE_SHAPE,
                slots=5,
                indices=(4, 1, 4),
                initial=(1, 0, 1),
                dtype=torch.float16,
                layout="permuted",
                index_dtype=torch.int64,
                metadata_strided=True,
            ),
        ),
        Cell(
            why="BF16 conversion with ragged head planes and integer fresh flags",
            spec=dict(
                shape=(3, 5, 7),
                slots=9,
                indices=(8, 0, 3, 1),
                initial=(1, 0, 2, 0),
                dtype=torch.bfloat16,
                layout="permuted",
                index_dtype=torch.int32,
                flag_dtype=torch.int32,
            ),
        ),
        Cell(
            why="FP32 state preserves finite values and signed zero",
            spec=dict(
                shape=(2, 3, 11),
                slots=4,
                indices=(3, 0),
                initial=(1, 1),
                dtype=torch.float32,
                layout="contiguous",
                index_dtype=torch.int64,
                flag_dtype=torch.int64,
            ),
        ),
        Cell(
            why="all fresh rows ignore negative and greater-than-2^24 slot metadata",
            spec=dict(
                shape=DEP4_STATE_SHAPE,
                slots=2,
                indices=(-1, 2**40 + 1),
                initial=(0, 0),
                dtype=torch.float16,
                layout="contiguous",
                index_dtype=torch.int64,
            ),
        ),
        Cell(
            why="48-layer dep4 page stride crosses signed 2^31 elements at slot 22",
            spec=dict(
                shape=DEP4_STATE_SHAPE,
                slots=24,
                indices=(22, 0, 23),
                initial=(1, 0, 1),
                dtype=torch.float16,
                layout="page48",
                index_dtype=torch.int32,
                large=True,
            ),
        ),
    )

    note = """
    The original seven cells match plain Torch bit for bit on SM100: FP16/BF16 conversion
    and FP32 copy, signed zero, strided metadata, permuted and page-strided pools,
    duplicate carried slots, and fresh rows with invalid padding indices. The
    graph probe stays bit-exact after changing the pool, slot indices and fresh
    flags, including dirty recycled slots and all-NaN fresh pools. The pool is
    unchanged by every cell; zero contexts produce an empty contiguous result.
    There is no floating-point arithmetic beyond FP16/BF16-to-FP32 conversion.
    This is only the prefill initial-state path; scan accumulation, recurrent
    pool precision, stochastic final-store rounding, and prefix-cache ownership
    are unchanged by the operation. Other architectures remain uncertified.

    Every address calculation promotes row, head, flattened plane offset, and
    slot index to int64 before multiplication. Actual dep4 state size is
    256*64*128 = 2^21 elements. A contiguous slot offset reaches 2^31 at slot
    1024; the runtime-style 48-layer page stride reaches it at slot 22, covered
    by the large cell (24 slots, about 4.32 GiB physical backing). Pool slots
    are independent of batch rows. Slot indices stay integer; the float32
    2^24+1 integer boundary is not an address-conversion limit. Carried indices
    that large require over 64 TiB even for contiguous FP16 dep4 state and are
    outside the GPU envelope; fresh indices above that boundary are tested.

    Shape/dtype/device/positive-stride metadata errors fail in the launcher.
    Carried indices must be valid; checking device values on the host would
    synchronize serving. Negative strides and zero-stride broadcast views are
    outside this contract. A zero-row metadata view returns empty FP32 output
    without launching a zero-sized grid.
    """

    def __call__(
        self, pool: torch.Tensor, indices: torch.Tensor, has_initial_state: torch.Tensor
    ) -> torch.Tensor:
        return launch_gather_initial_state_fp32(pool, indices, has_initial_state)

    def reference(
        self, pool: torch.Tensor, indices: torch.Tensor, has_initial_state: torch.Tensor
    ) -> torch.Tensor:
        """Plain Torch selects only carried slots and converts them exactly."""
        output = torch.zeros(
            (indices.shape[0], *pool.shape[1:]), dtype=torch.float32, device=pool.device
        )
        carried = has_initial_state != 0
        output[carried] = pool[indices[carried].long()].float()
        return output

    def is_valid(
        self, pool: torch.Tensor, indices: torch.Tensor, has_initial_state: torch.Tensor
    ) -> None:
        """Fresh rows never dereference their recycled or sentinel indices."""
        assert indices.shape == has_initial_state.shape
        carried = indices[has_initial_state != 0]
        assert bool(((carried >= 0) & (carried < pool.shape[0])).all()), (
            "carried state index outside the pool"
        )


gather_initial_state_fp32 = GatherInitialStateFp32()


def gather_and_mask_initial_state(
    pool: torch.Tensor, indices: torch.Tensor, has_initial_state: torch.Tensor
) -> torch.Tensor:
    """Read the selected slots in FP32 and clear recycled state for fresh prompts."""
    initial = pool[indices].to(torch.float32)
    initial.masked_fill_(~has_initial_state.view(-1, 1, 1, 1), 0)
    return initial

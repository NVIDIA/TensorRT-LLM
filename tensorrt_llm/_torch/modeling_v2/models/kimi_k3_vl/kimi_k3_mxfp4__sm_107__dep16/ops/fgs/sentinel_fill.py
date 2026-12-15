# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Re-arm FGS edge slots with their sentinel word (CuTe DSL bounded-grid fill, 128-bit stores)."""

from typing import Sequence, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.fgs.sentinel_fill import (
    sentinel_fill_,
    sentinel_fill_bounded_,
    sentinel_fill_spans_,
)

# Sentinel words of the edge dtypes: bf16 -0.0 pairs, fp32 -0.0, int32 zero, E4M3 -0.0 bytes, UE8M0 NaN bytes.
BF16_WORD = -0x7FFF8000
FP32_WORD = -0x80000000
ZERO_WORD = 0
E4M3_WORD = -0x7F7F7F80
UE8M0_WORD = -1


def _word_bytes(word: int) -> bytes:
    return word.to_bytes(4, "little", signed=True)


def _fill_reference(tensor: torch.Tensor, word: int) -> None:
    flat = tensor.reshape(-1).view(torch.uint8)
    pattern = torch.tensor(list(_word_bytes(word)), dtype=torch.uint8, device=tensor.device)
    flat.copy_(pattern.repeat(-(-flat.numel() // 4))[: flat.numel()])


def _lane_periodic(word: int, element_size: int) -> bool:
    raw = _word_bytes(word)
    return raw[:element_size] * (4 // element_size) == raw


class SentinelFill(OpWrapper):
    """Fill a contiguous, 16-byte-aligned ``tensor`` with the repeated 32-bit ``word``; in place, returns it.

    The grid holds at most ``max_ctas`` CTAs of ``threads`` threads, each storing ``unroll`` 16-byte vectors per
    round. A byte tail shorter than one vector is filled by ``torch`` with the word's first lane.
    """

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="registration of a [64, 49152] bf16 qkvg edge, 2 slots: above the 4 MiB CuTe cutoff, uncapped grid",
            spec=dict(shape=(2, 64, 49152), dtype=torch.bfloat16, word=BF16_WORD, max_ctas=1 << 30),
        ),
        Cell(
            why="a [64, 7168] bf16 x_norm slot with the default 16-CTA cap: grid-stride rounds",
            spec=dict(shape=(64, 7168), dtype=torch.bfloat16, word=BF16_WORD, max_ctas=16),
        ),
        Cell(
            why="fp32 slot of 3 x 7 elements: two vectors and a 4-byte-lane tail",
            spec=dict(shape=(3, 7), dtype=torch.float32, word=FP32_WORD, max_ctas=1 << 30),
        ),
        Cell(
            why="bf16 slot of 3 x 7 elements: a 2-byte-lane tail",
            spec=dict(shape=(3, 7), dtype=torch.bfloat16, word=BF16_WORD, max_ctas=1 << 30),
        ),
        Cell(
            why="E4M3 activation slot [128, 3072 + 5]: a 1-byte-lane tail",
            spec=dict(
                shape=(128, 3077), dtype=torch.float8_e4m3fn, word=E4M3_WORD, max_ctas=1 << 30
            ),
        ),
        Cell(
            why="UE8M0 scale slot [128, 96]: NaN-byte sentinel",
            spec=dict(shape=(128, 96), dtype=torch.uint8, word=UE8M0_WORD, max_ctas=1 << 30),
        ),
        Cell(
            why="int32 counter slab of 4096 words armed to zero",
            spec=dict(shape=(4096, 1), dtype=torch.int32, word=ZERO_WORD, max_ctas=1 << 30),
        ),
    )
    note = """
    Sizes and the grid are runtime values: one compile per (threads, unroll)
    serves every buffer; compile it (compile_sentinel_fill) before graph
    capture. Pieces above 4 GiB take one launch each. Only stores, no reads:
    the result is exact.
    """

    def __call__(
        self,
        tensor: torch.Tensor,
        word: int,
        max_ctas: int = 16,
        threads: int = 256,
        unroll: int = 4,
    ) -> torch.Tensor:
        return sentinel_fill_(tensor, word, max_ctas, threads, unroll)

    def reference(
        self,
        tensor: torch.Tensor,
        word: int,
        max_ctas: int = 16,
        threads: int = 256,
        unroll: int = 4,
    ) -> torch.Tensor:
        """Byte copy of the repeated word; ``max_ctas``, ``threads`` and ``unroll`` are ignored."""
        _fill_reference(tensor, word)
        return tensor

    def is_valid(
        self,
        tensor: torch.Tensor,
        word: int,
        max_ctas: int = 16,
        threads: int = 256,
        unroll: int = 4,
    ) -> None:
        assert _lane_periodic(word, tensor.element_size()), (
            "the byte tail repeats the word's first lane: the word must repeat with the element size"
        )


class SentinelFillSpans(OpWrapper):
    """Fill each contiguous, 16-byte-aligned ``(tensor, word)`` span; in place, returns None.

    ``MAX_SPANS`` spans share one launch, whose grid is sized by their total vectors (capped at ``max_ctas``); every
    CTA strides over every span. Byte tails fall back to ``SentinelFill``.
    """

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="a decode step's KDA chain flush at 8 rows: four bf16 edges, one span each, one launch",
            spec=dict(
                spans=(
                    ((8, 7168), BF16_WORD),
                    ((8, 224), BF16_WORD),
                    ((8, 12288), BF16_WORD),
                    ((8, 49152), BF16_WORD),
                ),
                dtype=torch.bfloat16,
            ),
        ),
        Cell(
            why="six spans at 64 rows: two launches, the second padded with empty spans",
            spec=dict(
                spans=tuple(
                    ((64, width), BF16_WORD) for width in (7168, 224, 12288, 49152, 12288, 7168)
                ),
                dtype=torch.bfloat16,
            ),
        ),
        Cell(
            why="one row of 7 bf16: no full vector, the tail only",
            spec=dict(spans=(((1, 7), BF16_WORD),), dtype=torch.bfloat16),
        ),
        Cell(
            why="spans of 61 x-norm slots at 1 row: many short spans",
            spec=dict(spans=tuple(((1, 7168), BF16_WORD) for _ in range(61)), dtype=torch.bfloat16),
        ),
    )
    note = """
    Compile (compile_sentinel_fill_spans) before graph capture. Spans are not
    read; the result is exact.
    """

    def __call__(
        self,
        spans: Sequence[Tuple[torch.Tensor, int]],
        max_ctas: int = 1 << 30,
        threads: int = 256,
        unroll: int = 4,
    ) -> None:
        sentinel_fill_spans_(spans, max_ctas, threads, unroll)

    def reference(
        self,
        spans: Sequence[Tuple[torch.Tensor, int]],
        max_ctas: int = 1 << 30,
        threads: int = 256,
        unroll: int = 4,
    ) -> None:
        """Byte copy of each span's repeated word; ``max_ctas``, ``threads`` and ``unroll`` are ignored."""
        for tensor, word in spans:
            _fill_reference(tensor, word)

    def is_valid(
        self,
        spans: Sequence[Tuple[torch.Tensor, int]],
        max_ctas: int = 1 << 30,
        threads: int = 256,
        unroll: int = 4,
    ) -> None:
        for tensor, word in spans:
            assert _lane_periodic(word, tensor.element_size()), (
                "the byte tail repeats the word's first lane: the word must repeat with the element size"
            )


class SentinelFillBounded(OpWrapper):
    """Fill the used rows of ``bounds.numel()`` equally spaced slots with the repeated 32-bit ``word``; in place.

    Slot ``s`` starts ``s * slot_bytes`` into the contiguous, 16-byte-aligned ``region`` and is filled for its first
    ``min(bounds[s] * row_bytes, cap_bytes)`` bytes; ``bounds`` (int32, on the device) is read when the fill runs.
    The byte counts must be multiples of 16.
    """

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="bf16 mix slots [64, 7168], bounds 1..64 rows used",
            spec=dict(
                slots=4,
                rows=64,
                width=7168,
                dtype=torch.bfloat16,
                word=BF16_WORD,
                bounds=(1, 17, 64, 33),
            ),
        ),
        Cell(
            why="bounds above the slot rows are capped at the slot",
            spec=dict(
                slots=2, rows=8, width=7168, dtype=torch.bfloat16, word=BF16_WORD, bounds=(100, 0)
            ),
        ),
        Cell(
            why="E4M3 activation slots [128, 3072] with 61 slots: grid shared by many slots",
            spec=dict(
                slots=61,
                rows=128,
                width=3072,
                dtype=torch.float8_e4m3fn,
                word=E4M3_WORD,
                bounds=tuple((7 * s) % 129 for s in range(61)),
            ),
        ),
    )
    note = """
    One launch per 4 GiB of slots; at most BOUNDED_CTAS CTAs share the slots of
    a launch. Compile (compile_sentinel_fill_bounded) before graph capture.
    Bytes past each slot's bound, and the slot padding, are not written.
    """

    def __call__(
        self,
        region: torch.Tensor,
        bounds: torch.Tensor,
        slot_bytes: int,
        cap_bytes: int,
        row_bytes: int,
        word: int,
        max_ctas: int = 1 << 30,
        threads: int = 256,
    ) -> None:
        sentinel_fill_bounded_(
            region, bounds, slot_bytes, cap_bytes, row_bytes, word, max_ctas, threads
        )

    def reference(
        self,
        region: torch.Tensor,
        bounds: torch.Tensor,
        slot_bytes: int,
        cap_bytes: int,
        row_bytes: int,
        word: int,
        max_ctas: int = 1 << 30,
        threads: int = 256,
    ) -> None:
        """Byte copy of the word over each slot's used rows; ``max_ctas`` and ``threads`` are ignored."""
        flat = region.reshape(-1).view(torch.uint8)
        for s, bound in enumerate(bounds.tolist()):
            used = min(max(bound, 0) * row_bytes, cap_bytes)
            _fill_reference(flat[s * slot_bytes : s * slot_bytes + used], word)


sentinel_fill = SentinelFill()
sentinel_fill_spans = SentinelFillSpans()
sentinel_fill_bounded = SentinelFillBounded()

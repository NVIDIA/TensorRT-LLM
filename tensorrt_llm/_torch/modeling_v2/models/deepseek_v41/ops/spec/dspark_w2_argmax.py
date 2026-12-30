# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One position of the DSpark draft's Markov chain (bias GEMM and ``tp_argmax.local_candidates``) on a replicated
head as one SM107 launch (``attention/kernels/blackwell/dspark/w2_argmax.py``)."""

from __future__ import annotations

import math

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.spec import sm107_kernel_available

# The kernel's vocabulary tile (its N; its K is the Markov rank, 256).
TILE = 128
#: Requests from which the fused launch beats the loop, with a margin (below it cuBLAS's small-M bias GEMM wins).
MIN_ROWS = 64
# DSv41's vocabulary (the replicated head's rows).
_VOCAB = 129280


def _kernel():
    from tensorrt_llm._torch.attention.kernels.blackwell.dspark import w2_argmax

    return w2_argmax


def part_columns(local_vocab: int, parts: int) -> list[tuple[int, int]]:
    """The op's part p covers local columns [start, end): ``local_vocab / 128`` tiles split as evenly as possible,
    the first ``tiles % parts`` parts one tile longer (the kernel's ``nt_start`` / ``nt_count``)."""
    tiles = local_vocab // TILE
    base, rem = divmod(tiles, parts)
    out = []
    for p in range(parts):
        start = p * base + min(p, rem)
        count = base + (1 if p < rem else 0)
        out.append((start * TILE, (start + count) * TILE))
    return out


class V41DSparkW2Argmax(OpWrapper):
    """``tp_argmax.local_candidates(base_step, F.linear(latent, w2), offset, global_vocab, packet)`` in one launch, on
    the packet's own part count: ``packet[b, p]`` = (max, lowest id + offset) over part p's ``part_columns``."""

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="the gate's edge: 64 requests, half an M tile",
            spec=dict(batch=MIN_ROWS, vocab=_VOCAB),
        ),
        Cell(why="one full M tile: 128 requests", spec=dict(batch=128, vocab=_VOCAB)),
        Cell(
            why="HI DEP16 rank, k3 cap 192: two M tiles, the second partial",
            spec=dict(batch=192, vocab=_VOCAB),
        ),
        Cell(
            why="HI DEP16 rank, k2 cap 680: six M tiles, 35 parts",
            spec=dict(batch=680, vocab=_VOCAB),
        ),
        Cell(
            why="HI DEP16 rank at a 271-request graph cap: three M tiles, 70 parts",
            spec=dict(batch=271, vocab=_VOCAB),
        ),
        Cell(
            why="a partial M tile below the gate, which the kernel still answers",
            spec=dict(batch=42, vocab=_VOCAB),
        ),
        Cell(
            why="ties: base and bias on a coarse grid, so equal sums pick the lowest id",
            spec=dict(batch=192, vocab=_VOCAB, ties=True),
        ),
        Cell(
            why="a vocabulary-shard view: offset into a wider global vocabulary",
            spec=dict(batch=130, vocab=32768, offset=32768, global_vocab=_VOCAB),
        ),
    )

    note = """
    The token ids are the contract the draft depends on: the test drives each cell's chain (masked embedding, this op
    or the loop's two launches, global_argmax) over the block sizes the lanes run (2, 3, 5) and requires the same ids
    (E0), eager and in a CUDA graph, and every packet within the BF16 rounding band of `reference`. The band: the
    kernel and torch sum the 256 exact BF16 products in different FP32 orders, so the BF16-rounded bias can differ by
    one BF16 ulp of the bias, and a candidate's id may differ only where the reference's own values at the two ids
    are within that band.

    Compiled per (V, global vocabulary, offset, parts, PDL) on the first eager call; a capture before it raises
    (`compile ... before CUDA graph capture`), which the loop's per-shape eager warm-up provides. The part count is
    `parts(batch)`: SMs // ceil(B / 128). Not certified: NaN logits (the kernel takes the first NaN,
    as local_candidates does, but no cell drives one), a Markov rank other than 256 and a V not a multiple of 128
    (both refused by `takes`).
    """

    @staticmethod
    def available() -> bool:
        """Whether this process can run the op: an SM107 device and a CuTe DSL build with tcgen05 (load time)."""
        return sm107_kernel_available(_kernel)

    @staticmethod
    def takes(latent: torch.Tensor, w2: torch.Tensor, base_step: torch.Tensor) -> bool:
        """Whether the loop routes this position here: the kernel's layouts and at least ``MIN_ROWS`` requests."""
        return (
            latent.dim() == 2
            and latent.shape[0] >= MIN_ROWS
            and _kernel().supported_shape(latent, w2, base_step)
        )

    @staticmethod
    def parts(batch: int, device: torch.device) -> int:
        """The packet's part count for ``batch`` requests (wave-balanced over the SMs)."""
        return _kernel().num_parts(batch, device)

    def __call__(
        self,
        latent: torch.Tensor,
        w2: torch.Tensor,
        base_step: torch.Tensor,
        offset: int,
        global_vocab: int,
        packet: torch.Tensor,
    ) -> torch.Tensor:
        _kernel().w2_local_candidates(latent, w2, base_step, offset, global_vocab, packet)
        return packet

    def reference(
        self,
        latent: torch.Tensor,
        w2: torch.Tensor,
        base_step: torch.Tensor,
        offset: int,
        global_vocab: int,
        packet: torch.Tensor,
    ) -> torch.Tensor:
        """The packet in torch: the true-FP32 bias rounded to BF16 once, added to the base in FP32, per part the max
        and its lowest id; ``packet`` gives the part count and is not written."""
        batch, parts = packet.shape[0], packet.shape[1]
        with true_fp32_matmul():
            bias = (latent.float() @ w2.float().t()).to(torch.bfloat16)
        logits = base_step.float() + bias.float()
        out = torch.empty((batch, parts, 2), dtype=torch.float32, device=latent.device)
        for p, (start, end) in enumerate(part_columns(w2.shape[0], parts)):
            if end == start:
                out[:, p, 0] = -math.inf
                out[:, p, 1] = float(global_vocab)
                continue
            seg = logits[:, start:end]
            best = seg.max(dim=1).values
            first = (seg == best[:, None]).to(torch.int32).argmax(dim=1)
            out[:, p, 0] = best
            out[:, p, 1] = (first + start + offset).float()
        return out

    def is_valid(
        self,
        latent: torch.Tensor,
        w2: torch.Tensor,
        base_step: torch.Tensor,
        offset: int,
        global_vocab: int,
        packet: torch.Tensor,
    ) -> None:
        # The kernel reads the layouts `takes` checks through TMA boxes; outside them it reads the wrong bytes.
        assert _kernel().supported_shape(latent, w2, base_step), (
            "latent [B, 256], w2 [V, 256], base [B, V] BF16"
        )
        # It writes packet[row, part] through a [B, parts, 2] contiguous FP32 layout and never checks one.
        assert packet.dtype == torch.float32 and packet.is_contiguous(), "packet: contiguous FP32"
        assert packet.dim() == 3 and packet.shape[0] == latent.shape[0] and packet.shape[2] == 2, (
            "packet [B, parts, 2]"
        )
        # Ids ride in FP32 and are not checked against the vocabulary: past 2**24, or past global_vocab, they are wrong.
        assert offset >= 0 and offset + w2.shape[0] <= global_vocab < 2**24, (
            "ids within the vocabulary, below 2**24"
        )


v41_dspark_w2_argmax = V41DSparkW2Argmax()

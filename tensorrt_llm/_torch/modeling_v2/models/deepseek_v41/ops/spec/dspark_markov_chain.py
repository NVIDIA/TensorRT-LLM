# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark draft's whole Markov block (all K positions) on a replicated head as one persistent SM107 launch, with
the token ids of ``CompactTPArgmax``'s greedy loop (``speculative/dspark_markov_persist_sm107.py``)."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.spec import sm107_kernel_available

#: Requests from which the persistent block beats the per-position loop and the W2G position.
MIN_ROWS = 32
_VOCAB = 129280


def _kernel():
    from tensorrt_llm._torch.speculative import dspark_markov_persist_sm107

    return dspark_markov_persist_sm107


class V41DSparkMarkovChain(OpWrapper):
    """``tokens [B, K]`` int64: ``tok[b, k] = argmax_v fp32(base[b, k, v]) + fp32(bf16(w1[tok[b, k - 1]] . w2[v]))``,
    NaN first and the lowest id on ties; ``tok[b, -1] = bonus[b]``, out-of-vocabulary ids embed as zeros."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(why="MID DEP16 rank, cap 51, block 5", spec=dict(batch=51, block=5, vocab=_VOCAB)),
        Cell(why="MID DEP16 rank, cap 42, block 5", spec=dict(batch=42, block=5, vocab=_VOCAB)),
        Cell(
            why="MID DEP16 rank, k4 cap 53, block 4",
            spec=dict(batch=53, block=4, vocab=_VOCAB),
        ),
        Cell(
            why="MID DEP16 rank, k4 cap 55, block 4",
            spec=dict(batch=55, block=4, vocab=_VOCAB),
        ),
        Cell(
            why="ties at k4 cap 51, block 4: the lowest id has to win",
            spec=dict(batch=51, block=4, vocab=_VOCAB, ties=True),
        ),
        Cell(why="the gate's edge: 32 requests", spec=dict(batch=MIN_ROWS, block=5, vocab=_VOCAB)),
        Cell(
            why="the kernel's top: 64 requests (64-row base box)",
            spec=dict(batch=64, block=5, vocab=_VOCAB),
        ),
        Cell(
            why="ties: base and both Markov weights on coarse grids, so the lowest id has to win",
            spec=dict(batch=51, block=5, vocab=_VOCAB, ties=True),
        ),
        Cell(
            why="NaN-salted base logits: the first NaN wins",
            spec=dict(batch=42, block=5, vocab=_VOCAB, nan=True),
        ),
        Cell(
            why="bonus ids outside the vocabulary embed as zeros",
            spec=dict(batch=51, block=5, vocab=_VOCAB, bonus_oob=True),
        ),
    )
    note = """
    The token ids are the contract: the test drives each cell's block through the loop (masked_embedding, F.linear,
    local_candidates, global_argmax per position) and this op, eager and in a CUDA graph over repeated launches (the
    exchange's tags advance per launch), and requires equal ids. `reference` is the same chain in torch with the bias
    summed in true FP32 and rounded to BF16 once (its ids may differ from the op's only where the BF16 bias rounding
    differs by an ulp between two FP32 summation orders).

    Compiled per (V, K, SMs, PDL) on the first eager call, and the exchange workspace allocated there; a
    capture before it raises, which the loop's per-shape eager warm-up provides. The CTAs spin on each other's entries:
    the launch needs its one-per-SM grid co-resident, which a predecessor that ends on its own grants. Not certified:
    B > 64 (refused by `takes`), block sizes other than 4 and 5 (refused), a vocabulary-sharded head (the loop gives it
    to the TP chain instead).
    """

    @staticmethod
    def available() -> bool:
        """Whether this process can run the op: an SM107 device and a CuTe DSL build with tcgen05 (load time)."""
        return sm107_kernel_available(_kernel)

    @staticmethod
    def takes(base: torch.Tensor, w2: torch.Tensor, w1: torch.Tensor, bonus: torch.Tensor) -> bool:
        return (
            base.dim() == 3
            and base.shape[0] >= MIN_ROWS
            and _kernel().supported(base, w2, w1, bonus)
        )

    def __call__(
        self, base: torch.Tensor, w2: torch.Tensor, w1: torch.Tensor, bonus: torch.Tensor
    ) -> torch.Tensor:
        return _kernel().markov_chain(base, w2, w1, bonus)

    def reference(
        self, base: torch.Tensor, w2: torch.Tensor, w1: torch.Tensor, bonus: torch.Tensor
    ) -> torch.Tensor:
        """The chain in torch: true-FP32 bias rounded to BF16, FP32 sum, NaN-first / lowest-id argmax per position."""
        b, k, v = base.shape
        tok = bonus.long()
        out = []
        for step in range(k):
            valid = (tok >= 0) & (tok < v)
            latent = torch.where(valid[:, None], w1[tok.clamp(0, v - 1)].float(), 0.0)
            with true_fp32_matmul():
                bias = (latent @ w2.float().t()).to(torch.bfloat16).float()
            logits = base[:, step].float() + bias
            nan = torch.isnan(logits)
            best = torch.where(
                nan.any(1),
                nan.to(torch.int32).argmax(1),
                logits.nan_to_num(-float("inf")).argmax(1),
            )
            out.append(best)
            tok = best
        return torch.stack(out, 1)

    def is_valid(
        self, base: torch.Tensor, w2: torch.Tensor, w1: torch.Tensor, bonus: torch.Tensor
    ) -> None:
        # The kernel reads these layouts through TMA boxes and raw addresses; outside them it reads the wrong bytes.
        assert _kernel().supported(base, w2, w1, bonus), (
            "base [B<=64, 5, V], w2 / w1 [V, 256] BF16, bonus int64 [B]"
        )


v41_dspark_markov_chain = V41DSparkMarkovChain()

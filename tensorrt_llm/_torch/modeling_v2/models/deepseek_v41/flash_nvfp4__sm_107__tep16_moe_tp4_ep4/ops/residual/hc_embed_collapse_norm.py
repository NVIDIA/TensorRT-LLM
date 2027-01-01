# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Layer 0's attention entry of a tep16 split decode step from the token ids in one launch (SM107, `MAX_ROWS`)."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

HC = 4
# one row per CTA keeps the split boundary's one-vector form at every row count up to here
MAX_ROWS = 64


def hc_embed_collapse_norm_capable(device: torch.device, vocab: int, hidden: int) -> bool:
    """Load-time capability: an SM107 device with the CuTe DSL and a table the kernel fits."""
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

    if not (IS_CUTLASS_DSL_AVAILABLE and torch.cuda.get_device_capability(device) == (10, 7)):
        return False
    from ...kernels.hc_embed_collapse_norm import hc_embed_collapse_norm_fits

    return hc_embed_collapse_norm_fits(vocab, hidden)


def hc_embed_collapse_norm_takes(n: int) -> bool:
    """Whether a step of `n` rows takes the launch on a capable device (shapes only, so every rank decides alike)."""
    return 0 < n <= MAX_ROWS


class HcEmbedCollapseNorm(OpWrapper):
    """`-> (residual [n, 4, d], layer_input [n, d])` BF16: `token_embedding`'s rows (zeros for ids outside the table)
    stacked 4 times, and `hc_post_collapse_norm(None, residual, None, None, pre_mix, norm_weight, norm_eps)[1]`."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(
            why="TP16 LL verify step: one request with five drafts (6 rows), layer 0's pre mix",
            spec=dict(n=6),
        ),
        Cell(
            why="TP16 LL verify step with rejected drafts padded as -1 and an id past the table",
            spec=dict(n=6, rejected=2, past=1),
        ),
        Cell(why="a single decode row", spec=dict(n=1)),
        Cell(
            why="64 rows (the launch's largest step) with a random pre mix",
            spec=dict(n=MAX_ROWS, mix=True),
        ),
    )
    note = (
        "Moves the table's bits and runs the split boundary's own collapse-norm code: the bits of `token_embedding`, "
        "the stack and `hc_post_collapse_norm` as three launches."
    )

    def __call__(
        self,
        input_ids: torch.Tensor,
        table: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from ...kernels.hc_embed_collapse_norm import hc_embed_collapse_norm_sm107

        return hc_embed_collapse_norm_sm107(input_ids, table, pre_mix, norm_weight, norm_eps)

    def reference(
        self,
        input_ids: torch.Tensor,
        table: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The masked table lookup stacked 4 times, then the collapse norm's float64 reference."""
        from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_collapse_norm import (
            hc_post_collapse_norm,
        )

        ids = input_ids.long()
        inside = (ids >= 0) & (ids < table.shape[0])
        rows = table[torch.where(inside, ids, 0)]
        rows = torch.where(inside[:, None], rows, torch.zeros_like(rows))
        residual = rows.unsqueeze(1).repeat(1, HC, 1)
        return hc_post_collapse_norm.reference(
            None, residual, None, None, pre_mix, norm_weight, norm_eps
        )

    def is_valid(
        self,
        input_ids: torch.Tensor,
        table: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
    ) -> None:
        n = input_ids.shape[0]
        assert input_ids.dim() == 1 and input_ids.dtype == torch.int32, "input_ids is int32 [n]"
        assert table.dim() == 2 and table.dtype == torch.bfloat16, "table is bf16 [vocab, d]"
        vocab, d = table.shape
        assert hc_embed_collapse_norm_takes(n), "1..64 rows"
        fits = hc_embed_collapse_norm_capable(table.device, vocab, d)
        assert fits, "an SM107 table the kernel fits"
        assert pre_mix.dtype == torch.float32 and pre_mix.shape == (n, HC), "pre_mix is fp32 [n, 4]"
        assert norm_weight.dtype == torch.bfloat16 and norm_weight.shape == (d,)
        assert all(t.is_contiguous() for t in (input_ids, table, pre_mix, norm_weight))
        assert all(t.data_ptr() % 16 == 0 for t in (table, pre_mix, norm_weight)), (
            "16-byte aligned operands (one vector per thread; the pre mix as one vector)"
        )
        assert norm_eps > 0

    @staticmethod
    def prepare(device: torch.device, vocab: int, hidden: int, norm_eps: float) -> None:
        """Build the kernel for the model's table when its device loads the model."""
        from ...kernels.hc_embed_collapse_norm import hc_embed_collapse_norm_prime

        with torch.cuda.device(device):
            hc_embed_collapse_norm_prime(vocab, hidden, norm_eps)


hc_embed_collapse_norm = HcEmbedCollapseNorm()

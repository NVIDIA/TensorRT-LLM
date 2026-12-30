# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fused BF16 routed experts of the SM90 MXFP8 ModelCore give the family's bits.

Each cell checks the op against its plain PyTorch reference within a band. It also compares the
op on bit patterns with the family code that the decoder runs without the op, so NaN sums
compare too.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.moe import _ACT_ROWS, grouped_experts
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default.experts_bf16 import (
    grouped_bf16_experts_sm90,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default.relu2 import (
    relu2_table,
)

__extra_import_path__ = ["../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="the fused expert glue runs the SM90 instructions of the family kernels",
)

#: The activation clamp of the checkpoint.
_CLAMP = 16.0
#: The band of the family's W8A16 experts against the same FP32 reference
#: (test_projection_ops.py). Both sides round each slot's activation and output to BF16, and
#: the GEMMs add the same products in another order.
_REFERENCE_TOLERANCE = dict(rtol=0.02, atol=0.02)


def _same_bits(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    assert actual.dtype == expected.dtype == torch.float32 and actual.shape == expected.shape
    return torch.equal(
        actual.contiguous().view(torch.int32), expected.contiguous().view(torch.int32)
    )


def _one_hot(experts: int, rows: int, cols: int, values: torch.Tensor) -> torch.Tensor:
    """[experts, rows, cols] BF16 with row ``r`` of expert ``e`` one-hot at ``(r + e) % cols``.

    The hot entry holds ``values[r % len(values)]``. Each output column is one input column times
    a value.
    """
    bank = torch.zeros((experts, rows, cols), dtype=torch.bfloat16, device="cuda")
    r = torch.arange(rows, device="cuda")
    for e in range(experts):
        bank[e, r, (r + e) % cols] = values[r % values.numel()].bfloat16()
    return bank


def _inputs(cell: Cell, tokens: int) -> tuple:
    """``(x, expert_ids, scores, up, down, ep_rank, clamp)`` of one call."""
    s = cell.spec
    gen = torch.Generator(device="cuda").manual_seed(cell.seed_base() + tokens)
    topk, experts, latent, inter = s["topk"], s["experts"], s["latent"], s["inter"]
    ep_rank = s.get("ep_rank", 0)
    total = experts * s.get("ep", 1)
    # Distinct experts per row, as the top-k selection routes them.
    keys = torch.rand((tokens, total), generator=gen, device="cuda")
    ids = keys.argsort(dim=1)[:, :topk].int()
    scores = torch.rand((tokens, topk), generator=gen, device="cuda")
    x = torch.randn((tokens, latent), generator=gen, device="cuda", dtype=torch.bfloat16)

    def bank(rows: int, cols: int) -> torch.Tensor:
        w = torch.randn((experts, rows, cols), generator=gen, device="cuda", dtype=torch.bfloat16)
        return w * cols**-0.5

    up, down = bank(inter, latent), bank(latent, inter)
    if s.get("remote_only"):
        ids = ids % experts  # every slot routes to EP rank 0
    if s.get("ties"):
        chosen = torch.randperm(total, generator=gen, device="cuda")[:topk]
        ids = torch.stack([chosen.roll(t) for t in range(tokens)]).int()
        ids[-1] = chosen[0]
    if s.get("extreme"):
        # Slot k of row t routes to expert (t + 3k) % experts, so only row 0 reaches expert 0.
        t = torch.arange(tokens, device="cuda")[:, None]
        ids = ((t + 3 * torch.arange(topk, device="cuda")) % experts).int()
        x = x * 4
        x[:, ::5] = 0.0
        x[:, 1::7] = -0.0
        # Up values from subnormal products to past the tanh saturation; expert 0 adds an
        # infinite and a NaN column. An infinite or NaN activation turns its whole slot NaN in the
        # down projection (inf * 0), and so does a huge weight. Rows 1 and 4 have neither.
        finite = [1.0, -1.0, 2.0**-130, 2.0**-120, 24.0, 64.0, 2.0**20, 0.0, -0.0, 3.0, -50.0]
        up = _one_hot(experts, inter, latent, torch.tensor(finite, device="cuda"))
        special = torch.tensor(finite + [float("inf"), float("nan")], device="cuda")
        up[0] = _one_hot(1, inter, latent, special)[0]
        down = _one_hot(
            experts, latent, inter, torch.tensor([1.0, -0.5, 2.0**-100, 2.0**60], device="cuda")
        )
        weights = torch.tensor([0.0, 1e-42, 1.0, 3e38, 0.5, -0.0], device="cuda")
        scores = weights[torch.arange(tokens * topk, device="cuda") % weights.numel()]
        scores = scores.view(tokens, topk)
    if s.get("strided"):
        wide = torch.randn(
            (tokens, latent + 24), generator=gen, device="cuda", dtype=torch.bfloat16
        )
        x = wide[:, 8 : 8 + latent]
        ids, scores = ids.t().contiguous().t(), scores.t().contiguous().t()
    return x, ids, scores, up, down, ep_rank, _CLAMP


@pytest.mark.parametrize("cell", grouped_bf16_experts_sm90.CELLS, ids=lambda c: c.why)
def test_grouped_bf16_experts_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    certifying(grouped_bf16_experts_sm90)
    kw = dict(table=relu2_table(torch.device("cuda"), _CLAMP), act_rows=_ACT_ROWS)
    for tokens in cell.spec["tokens"]:
        args = _inputs(cell, tokens)
        actual = grouped_bf16_experts_sm90(*args, **kw)
        with true_fp32_matmul():
            expected = grouped_bf16_experts_sm90.reference(*args, **kw)
        # A one-hot bank gives each output a single product, so the extreme cell keeps the
        # infinite and NaN outputs of the reference.
        torch.testing.assert_close(actual, expected, equal_nan=True, **_REFERENCE_TOLERANCE)
        family = grouped_experts(*args, act_rows=kw["act_rows"])
        assert _same_bits(actual, family), tokens
        if cell.spec.get("remote_only"):
            assert not actual.view(torch.int32).any(), "every remote slot sums as +0"
        else:
            assert bool((actual.isfinite() & (actual != 0)).any()), "the cell sums nothing"
        if cell.spec.get("extreme"):
            assert bool(actual.isnan().any()), "NaN slots reach the sum"


def test_empty_step_returns_the_family_empty_output() -> None:
    x = torch.empty((0, 256), dtype=torch.bfloat16, device="cuda")
    bank = torch.zeros((4, 256, 256), dtype=torch.bfloat16, device="cuda")
    ids = torch.empty((0, 10), dtype=torch.int32, device="cuda")
    scores = torch.empty((0, 10), device="cuda")
    table = relu2_table(torch.device("cuda"), _CLAMP)
    out = grouped_bf16_experts_sm90(x, ids, scores, bank, bank, 0, _CLAMP, table=table)
    assert out.shape == (0, 256) and out.dtype == torch.float32

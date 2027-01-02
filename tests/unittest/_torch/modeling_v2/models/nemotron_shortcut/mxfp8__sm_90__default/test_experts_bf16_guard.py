# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the guard of the fused BF16 routed experts."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.moe import _ACT_ROWS
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default import (
    experts_bf16,
    relu2,
)

pytestmark = pytest.mark.cpu_only


def _strided(table: torch.Tensor) -> torch.Tensor:
    """The entries of ``table`` in a view of stride 2."""
    return torch.stack((table, table), dim=1)[:, 0]


def _args(**change) -> dict:
    args = dict(
        x=torch.zeros((7, 16), dtype=torch.bfloat16),
        expert_ids=torch.zeros((7, 4), dtype=torch.int32),
        scores=torch.zeros((7, 4)),
        up=torch.zeros((8, 32, 16), dtype=torch.bfloat16),
        down=torch.zeros((8, 16, 32), dtype=torch.bfloat16),
        ep_rank=0,
        clamp=16.0,
        table=relu2.relu2_table(torch.device("cpu"), 16.0),
        act_rows=_ACT_ROWS,
    )
    args.update(change)
    return args


def test_guard_admits_the_decoder_inputs() -> None:
    op = experts_bf16.grouped_bf16_experts_sm90
    op.is_valid(**_args())
    op.is_valid(**_args(expert_ids=torch.zeros((7, 4), dtype=torch.int64), ep_rank=1))
    op.is_valid(**_args(x=torch.zeros((7, 40), dtype=torch.bfloat16)[:, 8:24]))


@pytest.mark.parametrize(
    "change,reason",
    [
        # A table of another clamp gives plausible activations of the wrong function.
        (dict(table=relu2.relu2_table(torch.device("cpu"), 7.0)), "under this clamp"),
        (dict(table=torch.zeros(256, dtype=torch.bfloat16)), "every BF16 code"),
        # FP16 codes read as BF16 ones look up the wrong activation.
        (
            dict(
                x=torch.zeros((7, 16), dtype=torch.half),
                up=torch.zeros((8, 32, 16), dtype=torch.half),
                down=torch.zeros((8, 16, 32), dtype=torch.half),
            ),
            "BF16 codes",
        ),
        # The family multiplies FP32 activations by FP64 weights in FP64.
        (dict(scores=torch.zeros((7, 4), dtype=torch.float64)), "FP32 routing weight"),
        # The permute reads a latent row per expert-ID row.
        (dict(expert_ids=torch.zeros((9, 4), dtype=torch.int32)), "one row of expert IDs"),
        # The unpermute reads rows of the latent width.
        (dict(down=torch.zeros((8, 24, 32), dtype=torch.bfloat16)), "latent width"),
        # The activation kernel reads the entry of code i at offset i of the table.
        (dict(table=_strided(relu2.relu2_table(torch.device("cpu"), 16.0))), "at offset i"),
    ],
    ids=lambda v: v if isinstance(v, str) else None,
)
def test_guard_refuses_inputs_it_would_compute_wrongly(change, reason) -> None:
    with pytest.raises(AssertionError, match=reason):
        experts_bf16.grouped_bf16_experts_sm90.is_valid(**_args(**change))

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the rubin_die_logits_schedule entry (the die-aware logits' per-step schedule, Rubin).

Every cell's schedule is gated against the entry's reference: each die's whole splits per request
and their partition over the die's SMs, exactly. The build is also captured in a CUDA graph and
replayed over new lengths and homes written in place.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_die_logits_schedule import (  # noqa: E501
    allocate_die_logits_schedule,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_die_logits_schedule import (  # noqa: E501
    build_rubin_die_logits_schedule as op,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../../..", ".", "../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 107,
    reason="the die-aware schedule needs Rubin's two locality domains",
)


def _homes(batch: int, layout: str, gen: torch.Generator) -> torch.Tensor:
    if layout == "random":
        return torch.randint(0, 2, (batch,), generator=gen, dtype=torch.int32)
    return torch.full((batch,), int(layout == "ones"), dtype=torch.int32)


def _build(spec, seed: int) -> dict:
    gen = torch.Generator().manual_seed(seed)
    lo, hi = spec["lens"]
    lens = torch.randint(lo, hi + 1, (spec["batch"],), generator=gen, dtype=torch.int32)
    schedule = allocate_die_logits_schedule(spec["batch"], torch.cuda.current_device())
    schedule.home.copy_(_homes(spec["batch"], spec["home"], gen))
    return dict(context_lens=lens.cuda(), schedule=schedule)


def _check(schedule, ref: dict) -> None:
    for d, sms in enumerate(schedule.die_sms):
        rows = [tuple(r) for r in schedule.schedule_meta[d, : sms + 1].tolist()]
        assert rows == ref["schedule_meta"][d], f"die {d}"


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell, certifying):  # noqa: F811
    certifying(op)
    args = _build(cell.spec, seed=len(cell.why))
    schedule = op(**args)
    torch.cuda.synchronize()
    _check(schedule, op.reference(**args))


def test_cuda_graph_replay():
    """One captured build serves every step: lengths and homes are rewritten in place."""
    batch = 12
    gen = torch.Generator().manual_seed(5)
    schedule = allocate_die_logits_schedule(batch, torch.cuda.current_device())
    lens = torch.ones(batch, dtype=torch.int32, device="cuda")
    op(lens, schedule)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op(lens, schedule)
    for _ in range(3):
        lens.copy_(torch.randint(1, 70000, (batch,), generator=gen, dtype=torch.int32))
        schedule.home.copy_(_homes(batch, "random", gen))
        graph.replay()
        torch.cuda.synchronize()
        _check(schedule, op.reference(lens, schedule))

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the k31_zero_padding_rows entry: its cells bitwise against its reference (the engine's
``SpecWorkerBase._zero_padding_rows``, in place)."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.zero_padding_rows import (  # noqa: E501
    k31_copy_zero_padding_rows as copy_op,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.zero_padding_rows import (
    k31_zero_padding_rows as op,
)

__extra_import_path__ = ["../../../..", "../.."]
from _k31_utils import on_sm
from _validating import certifying  # noqa: F401 — needs the path declared above

pytestmark = on_sm(103, reason="the K3.1 padding-rows entry is certified on sm_103")

DUMMY = 9


def _padding(kind: str, n: int) -> torch.Tensor:
    mask = torch.zeros(n, dtype=torch.bool)
    if kind == "last":
        mask[-1] = True
    elif kind == "all":
        mask[:] = True
    elif kind == "ends":
        mask[0] = mask[-1] = True
    elif kind == "some":
        mask[1::5] = True
    return mask


def _build(spec, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    n, rpr, vocab = spec["n"], spec["rows_per_request"], spec["vocab"]
    logits = 8.0 * torch.randn(n * rpr, vocab, generator=g, device="cuda")
    mask = _padding(spec["padding"], n).cuda()
    if spec["special"]:
        logits[:, ::7] = float("nan")
        logits[:, 3::11] = float("inf")
        logits[:, 5::13] = -0.0
    real = torch.randperm(DUMMY + 4 * n, generator=g, device="cuda")
    real = real[real != DUMMY][:n]
    slot_ids = torch.where(mask, torch.full_like(real, DUMMY), real).to(spec["ids"])
    return logits, slot_ids, DUMMY, rpr


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int32)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — fixture by name
    logits, slot_ids, dummy, rpr = _build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    certifying(op)
    expected = op.reference(logits.clone(), slot_ids, dummy, rpr)
    assert torch.equal(_bits(op(logits, slot_ids, dummy, rpr)), _bits(expected))


@pytest.mark.parametrize("cell", copy_op.CELLS, ids=[c.why for c in copy_op.CELLS])
def test_copy_preserves_logits_on_graph_replay(cell, certifying) -> None:  # noqa: F811 — fixture by name
    certifying(copy_op)
    logits, slots, dummy, width = _build(cell.spec, seed=138)
    before = logits.clone()
    result = copy_op(logits, slots, dummy, width)
    assert result.data_ptr() != logits.data_ptr()
    assert torch.equal(_bits(result), _bits(copy_op.reference(logits, slots, dummy, width)))
    assert torch.equal(_bits(logits), _bits(before))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = copy_op(logits, slots, dummy, width)
    for step in (1, 2):
        slots.copy_(torch.arange(slots.numel(), dtype=slots.dtype, device=slots.device))
        slots[step::3] = dummy
        logits[:, step::37] = -0.0 if step == 1 else float("inf")
        _bits(logits)[::7, 1::113] = 0x7FC01234  # preserve the NaN payload of each live row
        before = logits.clone()
        graph.replay()
        assert torch.equal(_bits(result), _bits(copy_op.reference(logits, slots, dummy, width)))
        assert torch.equal(_bits(logits), _bits(before))

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test: `verify_step_setup` against the composed ops of the decode target's step setup
(`pos3` copy, `cu_seqlens_from_seq_lens`, `SpeculativeRollback.begin`'s slot arithmetic and
`qsa_rollback_gather`), bitwise, eagerly and replayed from a CUDA graph; and every certified
cell against the entry's own reference, bitwise (all six outputs are copies or integer math)."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_rollback_planes import (  # noqa: E501
    ROW,
    plane_table,
    qsa_rollback_gather,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.verify_step_setup import (  # noqa: E501
    verify_step_setup,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm.cu_seqlens_from_seq_lens import (  # noqa: E501
    cu_seqlens_from_seq_lens,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401 — path above; fixture by name

assert torch.cuda.is_available(), "the verify step setup test requires a CUDA device"

DEV = "cuda"
TPB = 32
PAGES = 96
LAYERS = 12
MAX_BLOCKS = 6


def _case(batch, p, seed, negative=False):
    g = torch.Generator().manual_seed(seed)
    rows = batch * p
    full = torch.randint(0, 1 << 20, (3, 1, rows + 5), generator=g).to(DEV, torch.int32)
    position_ids = full[..., :rows]
    seq_lens = torch.full((batch,), p, dtype=torch.int32, device=DEV)
    slots = torch.randint(0, 64, (batch,), generator=g).to(DEV, torch.int32)
    req = torch.arange(batch).repeat_interleave(p).to(DEV, torch.int32)
    starts = torch.randint(0, MAX_BLOCKS * TPB - p - 20, (batch,), generator=g)
    logical = (starts.repeat_interleave(p) + torch.arange(p).repeat(batch)).to(DEV, torch.int64)
    if negative:
        logical[:p] -= starts[0] + 40  # a padded request: negative positions, one page back
    block_table = torch.randint(0, PAGES, (batch + 3, MAX_BLOCKS + 2), generator=g)
    block_table = block_table.to(DEV, torch.int32)[:, :MAX_BLOCKS]
    planes = [
        torch.randn(PAGES, TPB, 1, 128, generator=g).to(DEV, torch.bfloat16) for _ in range(LAYERS)
    ]
    return position_ids, seq_lens, slots, req, logical, block_table, planes


def _reference(position_ids, seq_lens, slots, req, logical, block_table, ptrs, strides):
    pos3 = torch.empty([3, position_ids.shape[-1]], dtype=torch.int32, device=DEV)
    pos3.copy_(torch.reshape(position_ids, [3, -1]))
    qsl = cu_seqlens_from_seq_lens(seq_lens, torch.int64)
    positions = logical.to(torch.long)
    pages = block_table[req.to(torch.long), positions // TPB].to(torch.long)
    within = positions % TPB
    index = qsa_rollback_gather(ptrs, strides, pages, within, LAYERS)
    return pos3, qsl, slots.to(torch.long), pages, within, index


def _bits(t):
    return t.view(torch.int16) if t.dtype == torch.bfloat16 else t


@pytest.mark.parametrize("negative", [False, True], ids=["positions", "negative_positions"])
@pytest.mark.parametrize("batch,p", [(1, 4), (17, 8), (255, 2)])
def test_setup_matches_composed_ops(batch, p, negative):
    position_ids, seq_lens, slots, req, logical, block_table, planes = _case(
        batch, p, batch * 7 + p, negative
    )
    ptrs, strides = plane_table(planes)
    ref = _reference(position_ids, seq_lens, slots, req, logical, block_table, ptrs, strides)
    got = verify_step_setup(
        position_ids, seq_lens, slots, req, logical, block_table, TPB, ptrs, strides, LAYERS
    )
    for a, b in zip(got, ref):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(_bits(a), _bits(b))


def test_setup_zero_length_rows_in_segmentation():
    position_ids, seq_lens, slots, req, logical, block_table, planes = _case(6, 2, 5)
    seq_lens.copy_(torch.tensor([2, 2, 2, 2, 2, 2], dtype=torch.int32))
    seq_lens[3:] = 0
    ptrs, strides = plane_table(planes)
    got = verify_step_setup(
        position_ids, seq_lens, slots, req, logical, block_table, TPB, ptrs, strides, LAYERS
    )
    assert torch.equal(got[1], cu_seqlens_from_seq_lens(seq_lens, torch.int64))


def test_setup_cuda_graph_follows_inputs():
    position_ids, seq_lens, slots, req, logical, block_table, planes = _case(8, 4, 11)
    ptrs, strides = plane_table(planes)
    args = (position_ids, seq_lens, slots, req, logical, block_table, TPB, ptrs, strides, LAYERS)
    verify_step_setup(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = verify_step_setup(*args)
    g = torch.Generator().manual_seed(12)
    for _ in range(3):
        logical.add_(torch.randint(0, 3, logical.shape, generator=g).to(DEV))
        position_ids.add_(1)
        for plane in planes:
            plane.copy_(torch.randn(plane.shape, generator=g).to(DEV, torch.bfloat16))
        graph.replay()
        torch.cuda.synchronize()
        ref = _reference(position_ids, seq_lens, slots, req, logical, block_table, ptrs, strides)
        for a, b in zip(out, ref):
            assert torch.equal(_bits(a), _bits(b))


@pytest.mark.parametrize(
    "cell", verify_step_setup.CELLS, ids=[c.why[:56] for c in verify_step_setup.CELLS]
)
def test_certified_cells(cell, certifying):  # noqa: F811
    """Each cell against the entry's reference: the class docstring's outputs in torch indexing."""
    certifying(verify_step_setup)
    spec = cell.spec
    position_ids, seq_lens, slots, req, logical, block_table, planes = _case(
        spec["batch"], spec["p"], zlib.crc32(cell.why.encode()) % 2**31
    )
    num_planes = spec["planes"]
    planes = planes[:num_planes]
    args = (position_ids, seq_lens, slots, req, logical, block_table, TPB)
    ptrs, strides = plane_table(planes)

    got = verify_step_setup(*args, ptrs, strides, num_planes)
    want = verify_step_setup.reference(*args, planes, num_planes)

    batch, rows = spec["batch"], spec["batch"] * spec["p"]
    shapes = [(3, rows), (batch + 1,), (batch,), (rows,), (rows,), (num_planes, rows, ROW)]
    dtypes = [torch.int32, torch.int64, torch.int64, torch.int64, torch.int64, torch.bfloat16]
    for a, b, shape, dtype in zip(got, want, shapes, dtypes):
        assert a.dtype == b.dtype == dtype and tuple(a.shape) == tuple(b.shape) == shape
        assert a.is_contiguous()
        assert torch.equal(_bits(a), _bits(b))

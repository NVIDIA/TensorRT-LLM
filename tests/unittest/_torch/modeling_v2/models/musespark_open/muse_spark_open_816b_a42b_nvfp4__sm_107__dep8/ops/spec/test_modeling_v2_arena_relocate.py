# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 entry arena_relocate (gen lever ``drafter_arena_inplace``).

Every cell of ``ArenaRelocate.CELLS`` is driven through the op, eagerly and as a CUDA-graph replay,
and compared bit for bit on every byte of the K and V storage with the entry's ``reference`` (the
same moves one slot at a time through a temporary): moved slots, untouched slots, duplicate
(padding) entries and the columns past each moved window alike.
"""

from __future__ import annotations

import random
import zlib

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.spec.arena_relocate import (  # noqa: E501
    arena_relocate as op,
)

__extra_import_path__ = ["../../../../..", "."]
from _validating import certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "arena_relocate requires a CUDA device"


def make_inputs(spec, seed):
    rng = random.Random(seed)
    g = torch.Generator(device="cuda").manual_seed(seed)
    slots, batch, layers, cols, runway = (
        spec["slots"],
        spec["batch"],
        spec["layers"],
        spec["cols"],
        spec["runway"],
    )
    region = cols + runway
    elems = spec["elems"]
    shape = (
        (slots, layers, region, elems // 128, 128)
        if elems % 128 == 0
        else (slots, layers, region, elems)
    )
    # Random bit patterns (finite BF16) so a misplaced column cannot compare equal by accident.
    k = (torch.randint(-(2**14), 2**14, shape, generator=g, device="cuda", dtype=torch.int16)).view(
        torch.bfloat16
    )
    v = (
        None
        if spec.get("no_v")
        else torch.randint(
            -(2**14), 2**14, shape, generator=g, device="cuda", dtype=torch.int16
        ).view(torch.bfloat16)
    )
    dup_tail = spec.get("dup_tail", 0)
    real = rng.sample(range(slots - 1), batch - dup_tail)
    slot_list = real + [slots - 1] * dup_tail
    off, ncols = [], []
    for b in range(batch):
        if b in spec["moving"]:
            o = runway + 1 if spec.get("small_off") else rng.randint(runway + 1, runway + 8)
        else:
            o = rng.randint(0, runway)
        n = rng.randint(1, min(cols - 16, region - o))
        off.append(o)
        ncols.append(n)
    t = lambda x: torch.tensor(x, dtype=torch.long, device="cuda")  # noqa: E731
    return k, v, t(slot_list), t(off), t(ncols), runway


def bits(x):
    return None if x is None else x.view(torch.int16).clone()


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_cell(cell, certifying):  # noqa: F811  (pytest fixture)
    certifying(op)
    k, v, slots, off, ncols, runway = make_inputs(cell.spec, zlib.crc32(cell.why.encode()))
    op.is_valid(k, v, slots, off, ncols, runway)
    k0, v0 = k.clone(), None if v is None else v.clone()
    rk, rv = k.clone(), None if v is None else v.clone()
    op.reference(rk, rv, slots, off, ncols, runway)
    op(k, v, slots, off, ncols, runway)
    torch.cuda.synchronize()
    assert torch.equal(bits(k), bits(rk))
    if v is not None:
        assert torch.equal(bits(v), bits(rv))
    moved = sum(
        1
        for b, o in enumerate(off.tolist())
        if o > runway and slots.tolist().index(slots.tolist()[b]) == b
    )
    if moved:
        assert not torch.equal(bits(k), bits(k0)), "nothing moved"
    else:
        assert torch.equal(bits(k), bits(k0))
    # The same launch captured in a CUDA graph and replayed on the original storage.
    k.copy_(k0)
    if v is not None:
        v.copy_(v0)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        op(k.clone(), None if v is None else v.clone(), slots, off, ncols, runway)  # warm
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op(k, v, slots, off, ncols, runway)
    k.copy_(k0)
    if v is not None:
        v.copy_(v0)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(bits(k), bits(rk))
    if v is not None:
        assert torch.equal(bits(v), bits(rv))


def test_is_valid_refuses():
    k = torch.zeros(2, 1, 8, 4, dtype=torch.bfloat16, device="cuda")
    idx = torch.zeros(1, dtype=torch.long, device="cuda")
    with pytest.raises(ValueError, match="int64"):
        op.is_valid(k, None, idx.int(), idx, idx, 1)
    with pytest.raises(ValueError, match="runway"):
        op.is_valid(k, None, idx, idx, idx, 0)
    with pytest.raises(ValueError, match="contiguous"):
        op.is_valid(k[:, :, ::2], None, idx, idx, idx, 1)

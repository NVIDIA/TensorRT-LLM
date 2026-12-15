# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ultra initial-state copy/cast/mask, page offsets, and live graph metadata.

The large SM100 cell uses
about 4.32 GiB backing storage to exercise real offsets past signed int32.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.ssm.gather_initial_state_fp32 import (
    DEP4_STATE_SHAPE,
    MAMBA_LAYERS,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.ssm.gather_initial_state_fp32 import (
    gather_initial_state_fp32 as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying  # noqa: E402,F401 — fixture by name

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="requires SM100",
)


def _pool(shape, slots, dtype, layout):
    heads, dim, state = shape
    if layout in ("page", "page48"):
        layers = MAMBA_LAYERS if layout == "page48" else 2
        pool = torch.empty_strided(
            (slots, heads, dim, state),
            (layers * heads * dim * state, dim * state, state, 1),
            dtype=dtype,
            device="cuda",
        )
    elif layout == "permuted":
        pool = torch.empty((slots, state, heads, dim), dtype=dtype, device="cuda").permute(
            0, 2, 3, 1
        )
    else:
        pool = torch.empty((slots, heads, dim, state), dtype=dtype, device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(2109 + slots)
    pool.normal_(generator=generator)
    # Exact copy/cast must preserve negative zero as well as tiny/large values.
    pool[:, 0, 0, : min(state, 4)] = torch.tensor(
        [-0.0, 0.0, torch.finfo(dtype).tiny, torch.finfo(dtype).max][: min(state, 4)],
        dtype=dtype,
        device="cuda",
    )
    return pool


def _metadata(values, dtype, strided=False):
    source = torch.tensor(values, dtype=dtype, device="cuda")
    if not strided:
        return source
    storage = torch.empty(3 * len(values) + 1, dtype=dtype, device="cuda")
    result = storage[1::3]
    result.copy_(source)
    return result


def _compare(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == torch.float32
    assert actual.is_contiguous()
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize(
    "cell",
    [
        pytest.param(c, id=c.why, marks=pytest.mark.large if c.spec.get("large") else ())
        for c in op.CELLS
    ],
)
def test_initial_state_cells(cell, certifying):  # noqa: F811
    certifying(op)
    spec = cell.spec
    pool = _pool(spec["shape"], spec["slots"], spec["dtype"], spec["layout"])
    indices = _metadata(spec["indices"], spec["index_dtype"], spec.get("metadata_strided", False))
    flags = _metadata(
        spec["initial"], spec.get("flag_dtype", torch.bool), spec.get("metadata_strided", False)
    )
    before = pool.clone()
    if spec["layout"] == "page48":
        assert indices[0].item() * pool.stride(0) > 2**31
    actual = op(pool, indices, flags)
    _compare(actual, op.reference(pool, indices, flags))
    bits = torch.int16 if pool.element_size() == 2 else torch.int32
    assert torch.equal(pool.contiguous().view(bits), before.contiguous().view(bits))
    fresh = flags == 0
    assert torch.count_nonzero(actual[fresh].view(torch.int32)).item() == 0


def test_dirty_recycled_slot_and_changed_graph_metadata(certifying):  # noqa: F811
    # Certification reads device metadata on the host. Only capture the kernel call.
    capture_call = op.__call__
    certifying(op)
    pool = _pool(DEP4_STATE_SHAPE, 5, torch.float16, "page")
    indices = _metadata((4, 0, 2), torch.int64, True)
    flags = _metadata((1, 0, 1), torch.bool, True)
    _compare(op(pool, indices, flags), op.reference(pool, indices, flags))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = capture_call(pool, indices, flags)
    for selected, initial in (((1, 3, 0), (0, 1, 1)), ((2, 2, 4), (1, 1, 0))):
        pool.add_(1.0)
        indices.copy_(torch.tensor(selected, device="cuda"))
        flags.copy_(torch.tensor(initial, dtype=torch.bool, device="cuda"))
        graph.replay()
        _compare(captured, op.reference(pool, indices, flags))
    # Poison all recycled slots and use invalid padding indices. Fresh branches
    # must return +0 without a pool or slot-index read.
    pool.fill_(torch.nan)
    indices.copy_(torch.tensor((-1, 2**40 + 1, -(2**40)), device="cuda"))
    flags.zero_()
    graph.replay()
    assert torch.count_nonzero(captured.view(torch.int32)).item() == 0
    # The same poisoned slot becomes valid only after its state is replaced.
    pool[4].fill_(2.0)
    indices.fill_(4)
    flags.fill_(True)
    graph.replay()
    _compare(captured, op.reference(pool, indices, flags))


def test_zero_context_rows(certifying):  # noqa: F811
    certifying(op)
    pool = _pool((2, 3, 7), 4, torch.float16, "contiguous")
    indices = torch.empty(0, dtype=torch.int32, device="cuda")
    flags = torch.empty(0, dtype=torch.bool, device="cuda")
    _compare(op(pool, indices, flags), op.reference(pool, indices, flags))


@pytest.mark.parametrize("invalid", ["rank", "dtype", "stride", "index", "flags", "length"])
def test_unsupported_metadata_raises(invalid):
    pool = _pool((2, 3, 7), 4, torch.float16, "contiguous")
    indices = _metadata((3, 0), torch.int32)
    flags = _metadata((1, 0), torch.bool)
    if invalid == "rank":
        pool = pool[0]
    elif invalid == "dtype":
        pool = pool.to(torch.int32)
    elif invalid == "stride":
        pool = pool[:1].expand(4, -1, -1, -1)
    elif invalid == "index":
        indices = indices.float()
    elif invalid == "flags":
        flags = flags.float()
    else:
        flags = flags[:1]
    with pytest.raises(ValueError):
        op(pool, indices, flags)

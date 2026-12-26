# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the moe_gelu catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.activation.moe_gelu import moe_gelu as op

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "moe_gelu requires a CUDA device"


def _build(spec: dict, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows = spec["num_tiles"] * spec["tile_tokens_dim"]
    x = torch.randn(rows, spec["interm_size"], generator=g, device="cuda").to(spec["dtype"])
    limits = torch.tensor(spec["limits"], dtype=torch.int32, device="cuda")
    non_exit = torch.tensor([spec["active_tiles"]], dtype=torch.int32, device="cuda")
    return x, limits, non_exit, spec["tile_tokens_dim"]


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    args = _build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    x, limits, non_exit, tile_tokens_dim = args
    out = op(*args)
    ref = op.reference(*args)

    row_idx = torch.arange(x.shape[0], device="cuda", dtype=torch.int32)
    tile_idx = row_idx // tile_tokens_dim
    active = (row_idx < int(non_exit.item()) * tile_tokens_dim) & (row_idx < limits[tile_idx])
    assert out.shape == x.shape and out.dtype == x.dtype
    torch.testing.assert_close(out[active], ref[active])


def test_guard_refuses_host_metadata_and_bad_input() -> None:
    x, limits, non_exit, tile_dim = _build(op.CELLS[0].spec, seed=5)
    with pytest.raises(AssertionError, match="CUDA tensor"):
        with validating(op):
            op(x, limits.cpu(), non_exit, tile_dim)

    with pytest.raises(AssertionError, match="CUDA tensor"):
        with validating(op):
            op(x, limits, non_exit.cpu(), tile_dim)

    with pytest.raises(AssertionError, match="contiguous"):
        with validating(op):
            op(x[::2], limits[: op.CELLS[0].spec["num_tiles"] // 2], non_exit, tile_dim)

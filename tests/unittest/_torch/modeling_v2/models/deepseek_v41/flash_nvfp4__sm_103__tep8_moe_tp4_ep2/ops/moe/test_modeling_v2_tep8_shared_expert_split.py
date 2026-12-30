# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tep8 op `shared_expert_split` against its reference (SM107), and the two TP16 replicas' ranges, which split
the piece between them once."""

import importlib
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))  # _validating
from _validating import certifying  # noqa: E402,F401

_SM107 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="sm_107 (VR200)",
)

_split = importlib.import_module(
    "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__tep8_moe_tp4_ep2.ops.moe."
    "shared_expert_split"
)
DEV = "cuda"
H, LIMIT, WIDTH = 5120, 10.0, 288  # the TP16 piece: 2304 / 8 columns, padded to 320


def _inputs(m: int, p: int, seed: int):
    """Six rows and a decode piece as `k32_shared_piece` lays it out: `WIDTH` columns, zero weights with unit scales
    in the padding."""
    gen = torch.Generator(device=DEV).manual_seed(seed)

    def fp8(rows, cols):
        return (torch.randn(rows, cols, generator=gen, device=DEV) * 0.5).to(torch.float8_e4m3fn)

    def codes(rows, cols):
        return torch.randint(
            118, 122, (rows, cols), generator=gen, device=DEV, dtype=torch.int32
        ).to(torch.uint8)

    w13, s13 = fp8(2 * p, H), codes(2 * p, H // 32)
    w2, s2 = fp8(H, p), codes(H, p // 32)
    for half in range(2):
        w13.view(torch.uint8)[half * p + WIDTH : (half + 1) * p] = 0
        s13[half * p + WIDTH : (half + 1) * p] = 127
    w2.view(torch.uint8)[:, WIDTH:] = 0
    s2[:, WIDTH // 32 :] = 127
    x = torch.randn(m, H, generator=gen, device=DEV).to(torch.bfloat16)
    return x, (w13, s13, w2, s2)


@_SM107
@pytest.mark.parametrize(
    "cell",
    _split.shared_expert_split.CELLS,
    ids=[c.why[:48] for c in _split.shared_expert_split.CELLS],
)
def test_shared_expert_split_cells(cell, certifying):  # noqa: F811
    certifying(_split.shared_expert_split)
    m, p, start, width = (cell.spec[k] for k in ("m", "piece", "start", "width"))
    at_exit = cell.spec.get("release_at_exit", False)
    x, piece = _inputs(m, p, seed=start + width)
    _split.shared_split_prime(torch.device(DEV), m, width, LIMIT)
    args = (x, *piece, LIMIT, start, width, at_exit)
    got = _split.shared_expert_split(*args)
    ref = _split.shared_expert_split.reference(*args)
    err = (got.float() - ref.float()).norm() / ref.float().norm()
    assert got.shape == (m, H) and got.dtype == torch.bfloat16 and err < 1e-2, float(err)
    if at_exit:  # the release point is timing only
        assert torch.equal(got, _split.shared_expert_split(*args[:-1]))


def test_replica_ranges_split_the_piece_once():
    """The TP16 layout: the two replicas' ranges cover the 288-column piece once, and each is a cell of the op."""
    (a, wa), (b, wb) = _split.shared_split_ranges(WIDTH)
    assert a == 0 and b == wa and wa + wb == WIDTH
    cells = {(c.spec["start"], c.spec["width"]) for c in _split.shared_expert_split.CELLS}
    assert {(a, wa), (b, wb)} <= cells

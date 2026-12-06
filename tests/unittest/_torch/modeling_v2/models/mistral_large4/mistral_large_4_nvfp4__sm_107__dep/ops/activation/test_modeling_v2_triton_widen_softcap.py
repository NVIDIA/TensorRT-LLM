# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 GPU test for the sm_107 dep target's triton_widen_softcap entry."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.activation.triton_widen_softcap import (  # noqa: E501
    triton_widen_softcap as op,
)

__extra_import_path__ = ["../../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="requires VR200/SM107",
)


def _logits(rows: int, cols: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(rows, cols, device="cuda", generator=gen) * 20).to(torch.bfloat16)


def _with_every_finite_bf16(x: torch.Tensor) -> torch.Tensor:
    bits = torch.arange(-32768, 32768, dtype=torch.int32, device="cuda").to(torch.int16)
    values = bits.view(torch.bfloat16)
    values = values[values.isfinite()]
    flat = x.view(-1)
    flat[: values.numel()] = values
    return x


def _assert_bitwise(out: torch.Tensor, ref: torch.Tensor, where: str) -> None:
    assert out.dtype == ref.dtype == torch.float32, (where, out.dtype, ref.dtype)
    assert out.shape == ref.shape, (where, out.shape, ref.shape)
    differ = out.view(torch.int32) != ref.view(torch.int32)
    assert not differ.any(), f"{where}: {int(differ.sum())} of {out.numel()} values differ"


@pytest.mark.parametrize("cell", op.CELLS, ids=[cell.why[:48] for cell in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    spec = cell.spec
    x = _with_every_finite_bf16(_logits(spec["rows"], spec["cols"], cell.seed_base()))
    _assert_bitwise(op(x, spec["cap"]), op.reference(x, spec["cap"]), cell.why)
    if spec["graph"]:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            op(x, spec["cap"])
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = op(x, spec["cap"])
        for replay in range(3):
            x.copy_(_logits(spec["rows"], spec["cols"], cell.seed_base() + 100 + replay))
            graph.replay()
            _assert_bitwise(out, op.reference(x, spec["cap"]), f"replay {replay}")


def test_nonfinite_and_guard_refusals() -> None:
    """+-inf caps to +-cap, nan stays nan, and invalid layouts/caps are refused by `is_valid`."""
    x = _logits(2, 8192, 5)
    x[0, :3] = torch.tensor([float("inf"), float("-inf"), float("nan")], dtype=torch.bfloat16)
    out = op(x, 30.0)
    ref = op.reference(x, 30.0)
    assert out[0, 0].item() == 30.0 and out[0, 1].item() == -30.0 and out[0, 2].isnan()
    torch.testing.assert_close(out, ref, rtol=0.0, atol=0.0, equal_nan=True)

    bad_cases = (
        (torch.zeros(4, 64, dtype=torch.float32), 30.0),
        (torch.zeros(4, 128, dtype=torch.bfloat16)[:, ::2], 30.0),
        (torch.zeros(2, 4, 64, dtype=torch.bfloat16), 30.0),
        (torch.zeros(4, 64, dtype=torch.bfloat16), 0.0),
        (torch.zeros(4, 64, dtype=torch.bfloat16), float("inf")),
        (torch.zeros(4, 64, dtype=torch.bfloat16), float("nan")),
    )
    for bad_x, bad_cap in bad_cases:
        with pytest.raises(ValueError):
            op.is_valid(bad_x, bad_cap)

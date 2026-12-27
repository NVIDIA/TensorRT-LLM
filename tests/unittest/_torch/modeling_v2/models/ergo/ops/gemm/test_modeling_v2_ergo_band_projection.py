# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 cells of the band projection: the FP32 reference and graph replay."""

from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.gemm.ergo_band_projection import (
    BandProjection,
    ergo_band_projection,
)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)


@pytest.mark.parametrize("cell", ergo_band_projection.CELLS, ids=lambda c: c.why)
def test_band_projection(
    cell: Cell,
    certifying: Callable[[OpWrapper], None],  # noqa: F811
) -> None:
    certifying(ergo_band_projection)
    spec = cell.spec
    rows, k, n, projection = spec["rows"], spec["k"], spec["n"], spec["projection"]
    captured = spec.get("captured", True)
    pdl = get_env_enable_pdl()
    device = torch.device("cuda", torch.cuda.current_device())
    plans = {(rows, projection): BandProjection(device, rows, k, n, pdl)}
    rng = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    x = torch.randn(rows, k, device="cuda", generator=rng).bfloat16()
    weight = (0.02 * torch.randn(n, k, device="cuda", generator=rng)).bfloat16().t()
    args = x, weight, projection, plans, captured, pdl
    expected = ergo_band_projection.reference(*args)
    actual = ergo_band_projection(*args)
    assert_within_ulp(actual, expected, element_ulp=2.0, rms_ulp=0.5)
    if not captured:
        return
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            replayed = ergo_band_projection(*args)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(replayed.view(torch.int16), actual.view(torch.int16))

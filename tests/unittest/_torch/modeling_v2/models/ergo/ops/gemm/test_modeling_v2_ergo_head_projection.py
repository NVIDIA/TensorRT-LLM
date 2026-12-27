# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 head projection: the FP32 reference on its cells, and cuBLAS's FP32 bits on every DEP16 tray head
shape, also when a CUDA graph replays it."""

from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.gemm.ergo_head_projection import (
    HeadProjection,
    ergo_head_projection,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)

K, VOCAB = 8192, 65536
# Tray projections of 5-12 requests per rank: target heads of 4 x 9 rows per request, draft heads of 4 x 8.
ROWS = [36 * b for b in range(5, 13)] + [32 * b for b in range(5, 13)]


@pytest.fixture(scope="module")
def weight() -> torch.Tensor:
    rng = torch.Generator(device="cuda").manual_seed(7)
    return (0.02 * torch.randn(VOCAB, K, device="cuda", generator=rng)).bfloat16()


def _plans(rows: int) -> dict[tuple[int, int], HeadProjection]:
    device = torch.device("cuda", torch.cuda.current_device())
    return {(rows, VOCAB): HeadProjection(device, rows, K, VOCAB, get_env_enable_pdl())}


def _tokens(rows: int) -> torch.Tensor:
    rng = torch.Generator(device="cuda").manual_seed(rows)
    return torch.randn(rows, K, device="cuda", generator=rng).bfloat16()


@pytest.mark.parametrize(
    "cell", ergo_head_projection.CELLS, ids=[c.why[:48] for c in ergo_head_projection.CELLS]
)
def test_certified_cells(
    cell,
    weight: torch.Tensor,
    certifying: Callable[[OpWrapper], None],  # noqa: F811
) -> None:
    certifying(ergo_head_projection)
    rows = cell.spec["rows"]
    plans = _plans(rows) if cell.spec.get("plan", True) else {}
    x = _tokens(rows)
    actual = ergo_head_projection(plans, x, weight)
    with true_fp32_matmul():
        reference = ergo_head_projection.reference(plans, x, weight)
    torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-4)


# MV2-EXCEPTION(unit-test): the head kernel promises cuBLAS's FP32 bits on every shape the tray serves
@pytest.mark.parametrize("rows", ROWS)
def test_tray_shapes_match_cublas(rows: int, weight: torch.Tensor) -> None:
    plans = _plans(rows)
    x = _tokens(rows)
    actual = ergo_head_projection(plans, x, weight)
    # The path it replaces: the same bits.
    expected = torch.mm(x, weight.t(), out_dtype=torch.float32)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            replayed = ergo_head_projection(plans, x, weight)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(replayed.view(torch.int32), actual.view(torch.int32))

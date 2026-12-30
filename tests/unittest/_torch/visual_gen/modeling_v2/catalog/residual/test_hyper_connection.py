# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.residual.hyper_connection import (
    hyper_connection_post,
    hyper_connection_pre,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="certified on SM100",
)


def _inputs(hidden, group_rows, mix_scale=1.0):
    generator = torch.Generator(device="cuda").manual_seed(19)

    def randn(*shape):
        return torch.randn(shape, device="cuda", generator=generator)

    streams = randn(sum(group_rows), 4, hidden).bfloat16()
    projections = randn(len(group_rows), 24, 4 * hidden) * (4 * hidden) ** -0.5
    scale = torch.tensor([0.7, 1.3, mix_scale], device="cuda")
    kwargs = dict(
        group_rows=group_rows,
        norm_eps=1e-6,
        sinkhorn_iters=20,
        sinkhorn_eps=1e-30,
        post_scale=2.0,
    )
    return (streams, projections, scale, randn(24)), kwargs


@pytest.mark.parametrize("cell", hyper_connection_pre.CELLS, ids=lambda cell: cell.why)
def test_hyper_connection_pre(cell):
    args, kwargs = _inputs(**cell.spec)
    hyper_connection_pre.is_valid(*args, **kwargs)
    post, mix, layer_input = torch.compile(hyper_connection_pre, fullgraph=True)(*args, **kwargs)
    expected_post, expected_mix, expected_input = hyper_connection_pre.reference(*args, **kwargs)
    torch.testing.assert_close(post, expected_post, rtol=0, atol=2e-3)
    torch.testing.assert_close(mix, expected_mix, rtol=0, atol=2e-3)
    torch.testing.assert_close(layer_input, expected_input, rtol=0.02, atol=0.02)


@pytest.mark.parametrize("cell", hyper_connection_post.CELLS, ids=lambda cell: cell.why)
def test_hyper_connection_post(cell):
    args, kwargs = _inputs(cell.spec["hidden"], (cell.spec["rows"],))
    post, mix, layer_input = hyper_connection_pre.reference(*args, **kwargs)
    args = (args[0], layer_input, post, mix)
    hyper_connection_post.is_valid(*args)
    actual = torch.compile(hyper_connection_post, fullgraph=True)(*args)
    expected = hyper_connection_post.reference(*args)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)

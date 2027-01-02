# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.residual.hyper_connection import (
    hyper_connection_pre,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.magi2.components import hyper_connection

pytestmark = pytest.mark.cpu_only


def test_residual_mix_keeps_tiny_entries() -> None:
    """The last two sources reach the last two targets only through entries near exp(-50)."""
    logits = torch.zeros(4, 4)
    logits[2:] = torch.tensor([[-50.0, -48.0, -50.0, -50.0], [-49.0, -50.0, -50.0, -47.0]])
    logits[:, 2:] -= 50.0
    module = hyper_connection.HyperConnection(hidden_size=8, groups=1)
    module.load(
        gain=torch.zeros(32),
        phi=torch.zeros(32, 24),
        alphas=[torch.ones(1)] * 3,
        biases=[torch.zeros(4), torch.zeros(4), logits],
    )
    _, mix, _ = hyper_connection_pre.reference(
        torch.ones(1, 4, 8),
        module.projection,
        module.scale,
        module.base,
        group_rows=[1],
        norm_eps=1e-6,
        sinkhorn_iters=20,
        sinkhorn_eps=hyper_connection._SINKHORN_EPS,
        post_scale=2.0,
    )
    # The same iteration on logarithms, which cannot lose small entries. The checkpoint stores
    # [target, source] and the kernel [source, target].
    expected = logits.T.double().log_softmax(-1).log_softmax(-2)
    for _ in range(19):
        expected = expected.log_softmax(-1).log_softmax(-2)
    torch.testing.assert_close(mix[0].double(), expected.exp(), rtol=0, atol=1e-4)

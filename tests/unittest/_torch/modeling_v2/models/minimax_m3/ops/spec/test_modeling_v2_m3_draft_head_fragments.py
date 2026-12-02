# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The draft head's BF16 fragment packing (``ops/spec/draft_head_reference``), on the host.

The fused draft step streams the drafter's lm_head shard as ``bf16_fragments`` of it, and its reference reads that
stream back through ``from_fragments``; the op's reference test builds its head from the fragments, so it does not
see whether the fragments hold the source weight. Here: ``from_fragments`` inverts ``bf16_fragments`` exactly, and
each sm_107 ModelCore's ``prepare_head`` builds the fragments of its shard with the rank's first global id.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops import (  # noqa: E501
    m3_draft_step as tp4_draft_step,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.spec import (  # noqa: E501
    m3_draft_step as tp4_draft_step_op,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops import (  # noqa: E501
    m3_draft_step as tp8_draft_step,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops.spec import (  # noqa: E501
    m3_draft_step as tp8_draft_step_op,
)

pytestmark = pytest.mark.cpu_only

_MODEL_CORES = {
    "sm107_tp4": (tp4_draft_step, tp4_draft_step_op),
    "sm107_tp8": (tp8_draft_step, tp8_draft_step_op),
}


def _weight(shape, seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=g) * 0.02).to(torch.bfloat16)


@pytest.mark.parametrize("model_core", sorted(_MODEL_CORES))
@pytest.mark.parametrize("shape", [(64, 96), (4096, 1024)], ids=["64x96", "4096x1024"])
def test_prepare_head_builds_the_bf16_fragments(model_core, shape) -> None:
    """The fragments round-trip to the source weight bit for bit (a pure reorder), and ``prepare_head`` builds them
    with the global id of the rank's first row, keeping the source weight."""
    kernels, spec = _MODEL_CORES[model_core]
    w = _weight(shape, 7 + shape[1])
    wf = spec.bf16_fragments(w)
    assert wf.shape == (shape[0] // 16, shape[1] // 16, 256)
    assert torch.equal(spec.from_fragments(wf), w)
    for rank in (0, 3):
        prepared = kernels.prepare_head(SimpleNamespace(weight=w, bias=None), rank)
        assert torch.equal(prepared.wf, wf)
        assert prepared.vocab_offset == rank * shape[0]
        assert prepared.weight is w

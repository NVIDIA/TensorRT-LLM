# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sm_120 target's forward hands the core the engine's step keywords, on CPU without a model: the bounded replay
plan reads `all_token_states_required` (False unless context logits are returned) and the Encoder recovery reads
`context_requests`; the logits processor gets the core's output and `return_context_logits`."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2 import (
        modeling,
    )
except NoTarget as error:  # a build without this target's library; a broken library still fails
    pytest.skip(str(error), allow_module_level=True)

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("context_logits", [False, True])
def test_step_keywords_reach_the_core(context_logits):
    seen = {}
    hidden = torch.zeros(3, 4)

    def core(**kwargs):
        seen["core"] = kwargs
        return hidden

    def logits(output, lm_head, attn_metadata, return_context_logits):
        seen["logits"] = (output, return_context_logits)
        return output

    target = object.__new__(modeling.ModelingV2DeepseekV41FlashMxfp4Sm120Tp4MoeTp2Ep2)
    torch.nn.Module.__init__(target)
    target.model, target.lm_head = core, None
    target.logits_processor = SimpleNamespace(forward=logits)
    requests = [SimpleNamespace(py_multimodal_data=None)]
    out = target.forward(
        attn_metadata=None,
        input_ids=torch.zeros(3, dtype=torch.int32),
        return_context_logits=context_logits,
        context_requests=requests,
    )
    assert out is hidden
    assert seen["core"]["all_token_states_required"] is context_logits
    assert seen["core"]["context_requests"] is requests
    assert seen["logits"] == (hidden, context_logits)

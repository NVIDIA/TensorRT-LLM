# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from _torch.pyexecutor.engine.runners.decoder.utils import cpu_decoder_runner, decoder_config

from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import metadata
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm._torch.speculative.dspark import DSparkSpecMetadata

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "opt_in, num_contexts, rows, reuse",
    [
        pytest.param(True, 0, range(9), True, id="all-generation-rows"),
        pytest.param(False, 0, range(8, -1, -1), False, id="default-hooks"),
        pytest.param(True, 1, range(8, -1, -1), False, id="with-context"),
        pytest.param(True, None, range(8, -1, -1), False, id="missing-attention-metadata"),
        pytest.param(True, 0, range(2, 9, 3), False, id="partial-verification"),
    ],
)
def test_verify_row_gather(
    monkeypatch, opt_in: bool, num_contexts: int | None, rows: range, reuse: bool
) -> None:
    model = torch.nn.Identity()
    model.config = SimpleNamespace(rope_scaling=None)
    model.model_config = SimpleNamespace(pretrained_config=model.config)
    model.extra_attrs = {}
    if opt_in:
        model.runtime_hooks = RuntimeHooks(skip_verify_row_gather=True)
    runner, _ = cpu_decoder_runner(decoder_config(disable_overlap_scheduler=True), model=model)

    spec = object.__new__(DSparkSpecMetadata)
    spec.gather_ids = torch.tensor(rows)
    monkeypatch.setattr(metadata, "create_spec_metadata", Mock(return_value=spec))
    assert runner._metadata.setup_speculative(None) is spec
    assert spec.skip_verify_row_gather is opt_in

    logits = torch.arange(36).view(9, 4)
    runner._model_forward = Mock(return_value={"logits": logits})
    sampled = []
    runner.sample_in_graph_callable = lambda outputs: sampled.append(outputs["logits"])
    inputs = {"spec_metadata": spec}
    if num_contexts is not None:
        inputs["attn_metadata"] = SimpleNamespace(
            num_contexts=num_contexts, on_update_kv_lens=Mock()
        )
    result = runner._forward_step(
        inputs, enable_spec_decode=True, runtime_draft_len=8, is_dummy=False
    )

    # An identity gather produces equal values but allocates a new tensor.
    assert (result["logits"] is logits) is reuse
    torch.testing.assert_close(result["logits"], logits[spec.gather_ids])
    assert len(sampled) == 1 and sampled[0] is result["logits"]

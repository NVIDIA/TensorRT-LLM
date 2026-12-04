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
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn

from tensorrt_llm.llmapi.rlhf_utils import WorkerExtension

pytestmark = pytest.mark.cpu_only


@torch.no_grad()
def test_begin_weight_update_releases_capture_and_prepares_modules() -> None:
    model = nn.Module()
    model.layer = nn.Module()
    model.layer.pre_reload_weights = MagicMock()
    model_engine = SimpleNamespace(
        model=model,
        model_loader=MagicMock(),
        unwrap_compiled_model_for_refit=MagicMock(),
    )
    extension = WorkerExtension.__new__(WorkerExtension)
    extension.engine = SimpleNamespace(model_engine=model_engine)

    extension.begin_weight_update()

    model_engine.unwrap_compiled_model_for_refit.assert_called_once_with()
    model_engine.model_loader.begin_update_weights.assert_called_once_with()
    model.layer.pre_reload_weights.assert_called_once_with()


@pytest.mark.parametrize("table_ready", [None, False, True])
@torch.no_grad()
def test_begin_weight_update_retires_dspark_stage0_graphs(table_ready, monkeypatch) -> None:
    from tensorrt_llm._torch.models.modeling_dspark import DSv4DSparkDraftModel
    from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import (
        CUDAGraphRunner,
        CUDAGraphRunnerConfig,
        KeyType,
    )
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import DecoderRunner
    from tensorrt_llm._torch.pyexecutor.model_engine import ModelEngine
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
    from tensorrt_llm.mapping import Mapping

    model = nn.Module()
    model.embedding = nn.Embedding(1, 2)
    model.embedding.weight.fill_(1)
    model.draft_model = nn.Module()
    draft = DSv4DSparkDraftModel.__new__(DSv4DSparkDraftModel)
    nn.Module.__init__(draft)
    draft._stage0_table = model.embedding.weight.detach().clone() if table_ready else None
    draft._stage0_ready = table_ready
    draft._stage0_disabled_for_refit = False
    model.draft_model.dspark_model = draft
    model_engine = ModelEngine.__new__(ModelEngine)
    model_engine._cleanup_done = True
    model_engine.model = model
    model_engine.model_loader = MagicMock()
    model_engine._torch_compile_backend = None
    runner = CUDAGraphRunner(
        CUDAGraphRunnerConfig(
            use_cuda_graph=False,
            cuda_graph_padding_enabled=True,
            cuda_graph_batch_sizes=[1, 2, 4, 8],
            max_cuda_graph_batch_size=8,
            max_beam_width=1,
            max_num_tokens=16,
            spec_config=None,
            use_mrope=False,
            original_max_total_draft_tokens=1,
            enable_attention_dp=False,
            is_encoder_decoder=False,
            batch_size=8,
            mapping=Mapping(),
            dist=None,
        )
    )
    runner.enabled = True
    monkeypatch.setattr(runner, "_can_run_cuda_graph_batch", lambda batch: True)
    draft_key, plain_key = KeyType(1, 1), KeyType(1, 0)
    mixed_key = KeyType(2, 1, num_contexts=1)
    batch_four_key = KeyType(4, 1)
    captures = {key: MagicMock() for key in (draft_key, plain_key, mixed_key, batch_four_key)}
    runner.graphs.update(captures)
    runner.graph_metadata.update(
        {key: {"attn_metadata": object(), "spec_metadata": None} for key in captures}
    )
    runner.graph_outputs.update({key: MagicMock() for key in captures})
    dummy = SimpleNamespace(py_draft_tokens=[0])
    runner.padding_dummy_requests[1] = dummy
    model_engine._runner = MagicMock(spec=DecoderRunner)
    model_engine._runner.cuda_graph_runner = runner
    model_engine._runner.release_graphs.side_effect = runner.clear
    synchronize = MagicMock()
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    extension = WorkerExtension.__new__(WorkerExtension)
    monkeypatch.setattr(
        extension, "engine", SimpleNamespace(model_engine=model_engine), raising=False
    )

    if table_ready:
        table = draft._stage0_table
        reset = captures[draft_key].reset
        reset.side_effect = RuntimeError("could not release graphs")
        with pytest.raises(RuntimeError, match="could not release graphs"):
            extension.begin_weight_update()
        assert draft._stage0_table is table
        assert draft._stage0_ready is True
        assert not draft._stage0_disabled_for_refit
        model_engine.model_loader.begin_update_weights.assert_not_called()
        assert runner.graphs == captures
        reset.side_effect = None
        reset.reset_mock()
        synchronize.reset_mock()

    extension.begin_weight_update()

    assert draft._stage0_table is None
    assert draft._stage0_disabled_for_refit is (table_ready is not None)
    if table_ready is None:
        synchronize.assert_not_called()
        assert runner.graphs == captures
        return
    synchronize.assert_called_once_with()
    assert draft._stage0_ready is False
    captures[draft_key].reset.assert_called_once_with()
    captures[mixed_key].reset.assert_called_once_with()
    assert runner.graphs == {key: captures[key] for key in (plain_key, batch_four_key)}
    assert runner.graph_metadata.keys() == runner.graph_outputs.keys() == runner.graphs.keys()
    captures[batch_four_key].reset.assert_not_called()
    model.embedding.weight.fill_(2)
    model_engine._runner.release_graphs.assert_not_called()

    def run(batch_size):
        batch = ScheduledRequests()
        batch.generation_requests = [
            SimpleNamespace(py_draft_tokens=[0]) for _ in range(batch_size)
        ]
        with runner.pad_batch(batch, resources, runtime_draft_len=1):
            _, _, key = runner.maybe_get_cuda_graph(batch, True, None)
            if key is None:
                return model.embedding(torch.zeros(batch_size, dtype=torch.long))
            assert key == batch_four_key
            if batch_size == 3:
                assert batch.generation_requests[-1] is dummy
            return runner.graphs[key].replay()

    resources = MagicMock()
    captures[batch_four_key].replay.side_effect = lambda: model.embedding(
        torch.zeros(4, dtype=torch.long)
    )
    torch.testing.assert_close(run(1), torch.full((1, 2), 2.0))
    assert captures[batch_four_key].replay.call_count == 0
    torch.testing.assert_close(run(4), torch.full((4, 2), 2.0))
    torch.testing.assert_close(run(3), torch.full((4, 2), 2.0))
    assert captures[batch_four_key].replay.call_count == 2
    resources.get_resource_manager.assert_not_called()


def test_finish_weight_update_invalidates_cache_and_recaptures() -> None:
    resource_manager = object()
    model_engine = SimpleNamespace(
        restore_compiled_model_after_refit=MagicMock(),
    )
    engine = SimpleNamespace(
        model_engine=model_engine,
        resource_manager=resource_manager,
        reset_prefix_cache=MagicMock(),
    )
    extension = WorkerExtension.__new__(WorkerExtension)
    extension.engine = engine

    with patch("torch.cuda.synchronize") as synchronize:
        extension.finish_weight_update()

    engine.reset_prefix_cache.assert_called_once_with()
    synchronize.assert_called_once_with()
    model_engine.restore_compiled_model_after_refit.assert_called_once_with(resource_manager)


@torch.no_grad()
def test_finalize_weight_update_refreshes_post_load_state() -> None:
    model = nn.Module()
    model.norm = nn.Module()
    model.norm._fused_norm_weight = torch.tensor([0.5, 1.0], dtype=torch.bfloat16)

    def post_load_weights() -> None:
        model.norm._fused_norm_weight = torch.tensor([1.5, 2.0], dtype=torch.bfloat16)

    model.norm.post_load_weights = post_load_weights
    model_loader = MagicMock()
    extension = WorkerExtension.__new__(WorkerExtension)
    extension.engine = SimpleNamespace(
        model_engine=SimpleNamespace(model=model, model_loader=model_loader)
    )

    extension.finalize_weight_update()

    model_loader.finalize_update_weights.assert_called_once_with()

    torch.testing.assert_close(
        model.norm._fused_norm_weight,
        torch.tensor([1.5, 2.0], dtype=torch.bfloat16),
        atol=0.0,
        rtol=0.0,
    )

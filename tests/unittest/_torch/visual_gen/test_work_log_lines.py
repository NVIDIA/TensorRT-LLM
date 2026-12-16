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
"""The JSON lines that record the work a VisualGen server did: engine settings and requests."""

import datetime
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.visual_gen import executor as executor_module
from tensorrt_llm._torch.visual_gen.executor import DiffusionExecutor, DiffusionRequest
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.serve import openai_video_routes
from tensorrt_llm.visual_gen import VisualGenArgs, VisualGenParams

pytestmark = pytest.mark.cpu_only


def _lines(info, prefix):
    return [
        json.loads(call.args[0][len(prefix) :])
        for call in info.call_args_list
        if call.args[0].startswith(prefix)
    ]


class _Pipeline(torch.nn.Module):
    transformer_components = ["transformer"]

    def __init__(self, dtype):
        super().__init__()
        self.transformer = torch.nn.Linear(2, 2).to(dtype)
        self.denoise_progress = None


def _executor(args, pipeline):
    executor = DiffusionExecutor.__new__(DiffusionExecutor)
    executor.visual_gen_args = args
    executor.pipeline = pipeline
    executor.world_size = 4
    return executor


def test_engine_line_records_the_loaded_dtypes_and_resolved_settings():
    args = VisualGenArgs(
        attention_config={"backend": "FA4"},
        parallel_config={"ulysses_size": 4},
        cuda_graph_config={"enable": False},
    )
    with patch.object(executor_module.logger, "info") as info:
        _executor(args, _Pipeline(torch.bfloat16))._log_engine()
    [engine] = _lines(info, "visual_gen_engine: ")
    assert engine["dit_dtypes"] == ["bfloat16"]
    assert engine["attention_backend"] == "FA4"
    assert (engine["world_size"], engine["ulysses_size"], engine["tp_size"]) == (4, 4, 1)
    assert engine["quant_algo"] is None
    assert not any(
        engine[key]
        for key in ("quant_attention", "sparse_attention", "step_cache", "lora", "cpu_offload")
    )
    assert engine["cuda_graphs"] is False


def test_engine_line_shows_a_cast_checkpoint():
    with patch.object(executor_module.logger, "info") as info:
        _executor(VisualGenArgs(), _Pipeline(torch.float16))._log_engine()
    [engine] = _lines(info, "visual_gen_engine: ")
    assert engine["dit_dtypes"] == ["float16"]


@pytest.mark.parametrize(
    ("loops", "completed", "total"),
    [([[49, 49]], 49, 49), ([[20, 49]], 20, 49), ([], 0, 0), ([[3, 3], [5, 5]], 8, 8)],
    ids=["complete", "stopped", "never_started", "two_loops"],
)
def test_denoise_line_names_the_request_its_parameters_and_steps(loops, completed, total):
    params = VisualGenParams(
        width=1344, height=768, num_frames=124, frame_rate=24.0, num_inference_steps=50, seed=11
    )
    pipeline = _Pipeline(torch.bfloat16)
    pipeline.denoise_progress = loops
    request = DiffusionRequest(request_id=7, prompt=["a prompt"], params=params)
    with patch.object(executor_module.logger, "info") as info:
        _executor(VisualGenArgs(), pipeline)._log_denoise(request)
    [line] = _lines(info, "visual_gen_denoise: ")
    assert line == {
        "request_id": 7,
        "width": 1344,
        "height": 768,
        "num_frames": 124,
        "fps": 24.0,
        "num_inference_steps": 50,
        "seed": 11,
        "completed": completed,
        "total": total,
        "loops": len(loops),
    }
    # The prompt never reaches the line.
    assert "a prompt" not in info.call_args_list[0].args[0]


def test_denoise_line_per_request_of_a_batch():
    pipeline = _Pipeline(torch.bfloat16)
    pipeline.denoise_progress = [[4, 4]]
    request = DiffusionRequest(
        request_id=3,
        prompt=["a", "b"],
        params=VisualGenParams(seed=1),
        batch_info=SimpleNamespace(request_ids=(3, 4), seeds=(1, 9)),
    )
    with patch.object(executor_module.logger, "info") as info:
        _executor(VisualGenArgs(), pipeline)._log_denoise(request)
    # Each request logs the seed its noise came from, not the merged call's first seed.
    lines = _lines(info, "visual_gen_denoise: ")
    assert [(line["request_id"], line["seed"]) for line in lines] == [(3, 1), (4, 9)]


def test_request_line_maps_the_job_to_its_engine_request():
    handle = SimpleNamespace(request_id=7)
    with patch.object(openai_video_routes.logger, "info") as info:
        openai_video_routes._log_engine_request("video_abc", handle)
    assert _lines(info, "visual_gen_request: ") == [{"job_id": "video_abc", "request_id": 7}]


@pytest.mark.parametrize("dict_quant", [False, True])
def test_args_record_keeps_paths_and_free_form_maps_out(dict_quant):
    sentinel = "/sentinel/adapter-dir/lora.safetensors"
    quant = (
        {"quant_algo": "FP8", "dynamic": True, "calib_file": sentinel, sentinel: 1}
        if dict_quant
        else QuantConfig(quant_algo=QuantAlgo.FP8)
    )
    args = VisualGenArgs(
        model="/sentinel/model-dir",
        revision="sentinel-revision",
        quant_config=quant,
        attention_config={"backend": "FA4"},
        parallel_config={"ulysses_size": 2},
        vae_config={"quant_conv_config": {"quant_algo": "FP8", "tables": {sentinel: 1}}},
        video_encoding_config={"x264_preset": "ultrafast", "x264_crf": 18},
        runtime_lora_config={"path": sentinel, "scale": 0.5, "target_components": ["transformer"]},
        pipeline_config={
            "text_encoder_path": sentinel,
            sentinel: {"dir": [sentinel, 3]},
            "stamp": datetime.date(2026, 12, 16),
        },
    )
    record = executor_module.visual_gen_args_log_record(args)
    assert "sentinel" not in json.dumps(record, sort_keys=True)
    assert "model" not in record and "revision" not in record
    assert record["video_encoding_config"] == {"x264_preset": "ultrafast", "x264_crf": 18}
    assert record["attention_config"]["backend"] == "FA4"
    assert record["parallel_config"]["ulysses_size"] == 2
    # A LoRA adapter shows as enabled, without its location or other settings.
    assert record["runtime_lora_enabled"] is True
    assert "runtime_lora_config" not in record
    # A free-form dict, at any depth, shows only its number of entries: its keys and values,
    # including non-JSON ones, can be paths.
    assert record["pipeline_config"] == 3
    assert record["vae_config"]["quant_conv_config"] == 2
    if dict_quant:
        assert record["quant_config"] == 4
    else:
        assert record["quant_config"]["quant_algo"] == "FP8"


def test_args_record_without_lora():
    record = executor_module.visual_gen_args_log_record(VisualGenArgs())
    assert record["runtime_lora_enabled"] is False
    assert record["pipeline_config"] == 0

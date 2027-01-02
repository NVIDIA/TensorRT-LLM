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

import contextlib
import datetime
import json
import queue
from types import SimpleNamespace
from typing import Any, Iterable, Optional
from unittest.mock import MagicMock, patch

import pytest
import torch

from tensorrt_llm import _visual_gen_work_log as work_log
from tensorrt_llm._torch.visual_gen import executor as executor_module
from tensorrt_llm._torch.visual_gen.batching import BatchInfo
from tensorrt_llm._torch.visual_gen.executor import DiffusionExecutor, DiffusionRequest
from tensorrt_llm._torch.visual_gen.output import PipelineOutput
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline
from tensorrt_llm._torch.visual_gen.profiler import VisualGenProfiler
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.serve.api.visual_gen import serving_videos
from tensorrt_llm.visual_gen import (
    AttentionConfig,
    TeaCacheConfig,
    VideoSparseAttentionConfig,
    VisualGenArgs,
    VisualGenParams,
)

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "tag, expected",
    [
        (work_log.ARGS_TAG, "visual_gen_args"),
        (work_log.ENGINE_TAG, "visual_gen_engine"),
        (work_log.REQUEST_TAG, "visual_gen_request"),
        (work_log.DENOISE_TAG, "visual_gen_denoise"),
    ],
)
def test_work_record_format(tag, expected):
    fields = {"z": 2, "a": 1}
    assert work_log.format_work_record(tag, fields) == (
        expected + ': {"a": 1, "schema_version": 1, "z": 2}'
    )
    assert "schema_version" not in fields


def test_args_record_with_infinite_teacache_threshold():
    args = VisualGenArgs(cache_config=TeaCacheConfig(teacache_thresh=float("inf")))
    fields = executor_module.visual_gen_args_log_record(args)
    line = work_log.format_work_record(work_log.ARGS_TAG, fields)
    record = json.loads(line.removeprefix("visual_gen_args: "))
    assert record["cache_config"]["teacache_thresh"] == "Infinity"
    assert fields["cache_config"]["teacache_thresh"] == float("inf")


def test_work_record_normalizes_nested_nonfinite_floats():
    fields = {"values": [{"limits": (float("-inf"), float("inf"), float("nan"))}, 0.5, None]}
    line = work_log.format_work_record(work_log.ENGINE_TAG, fields)
    record = json.loads(line.removeprefix("visual_gen_engine: "))
    assert record["values"] == [{"limits": ["-Infinity", "Infinity", "NaN"]}, 0.5, None]


def _lines(info: MagicMock, prefix: str) -> list[dict[str, Any]]:
    return [
        json.loads(call.args[0][len(prefix) :])
        for call in info.call_args_list
        if call.args[0].startswith(prefix)
    ]


class _Pipeline(torch.nn.Module):
    transformer_components = ["transformer"]

    def __init__(
        self,
        dtype: torch.dtype,
        quant_config: Optional[QuantConfig] = None,
        model_configs: Optional[dict[str, Any]] = None,
        attention: Optional[AttentionConfig] = None,
    ) -> None:
        super().__init__()
        self.transformer = torch.nn.Linear(2, 2).to(dtype)
        self.denoise_progress = None
        # The loaded configs: the quantization and attention the server config, the checkpoint
        # and the pipeline resolve to.
        self.pipeline_config = SimpleNamespace(
            quant_config=quant_config or QuantConfig(),
            model_configs=model_configs or {},
            attention=attention or AttentionConfig(),
            torch_compile=SimpleNamespace(enable=True),
        )


def _executor(args: VisualGenArgs, pipeline: torch.nn.Module) -> DiffusionExecutor:
    executor = DiffusionExecutor.__new__(DiffusionExecutor)
    executor.visual_gen_args = args
    executor.pipeline = pipeline
    executor.world_size = 4
    return executor


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bfloat16", "float16"])
def test_engine_line_records_the_loaded_dtypes_and_resolved_settings(dtype: torch.dtype) -> None:
    args = VisualGenArgs(
        attention_config={"backend": "FA4"},
        parallel_config={"ulysses_size": 4},
        cuda_graph_config={"enable": False},
    )
    # A float16 transformer is a cast checkpoint: the line gives the dtype as loaded.
    pipeline = _Pipeline(dtype, attention=args.attention_config)
    pipeline.pipeline_config.torch_compile.enable = False
    with patch.object(executor_module.logger, "info") as info:
        _executor(args, pipeline)._log_engine()
    [engine] = _lines(info, "visual_gen_engine: ")
    assert engine["schema_version"] == 1
    assert engine["dit_dtypes"] == [str(dtype).removeprefix("torch.")]
    assert engine["attention_backend"] == "FA4"
    assert (engine["world_size"], engine["ulysses_size"], engine["tp_size"]) == (4, 4, 1)
    assert engine["quant_algo"] is None
    assert engine["quant_algos"] == {"transformer": None}
    assert not any(
        engine[key]
        for key in ("quant_attention", "sparse_attention", "step_cache", "lora", "cpu_offload")
    )
    assert engine["cuda_graphs"] is False
    assert args.torch_compile_config.enable is True
    assert engine["torch_compile"] is False


def test_engine_line_shows_the_attention_the_pipeline_resolved_at_load():
    # The server config keeps the default attention; the pipeline resolves TRTLLM with video
    # sparse attention when it loads, as FastH3 does.
    loaded = AttentionConfig(
        backend="TRTLLM", sparse_attention_config=VideoSparseAttentionConfig(vsa_sparsity=0.8)
    )
    args = VisualGenArgs()
    with patch.object(executor_module.logger, "info") as info:
        _executor(args, _Pipeline(torch.bfloat16, attention=loaded))._log_engine()
    [engine] = _lines(info, "visual_gen_engine: ")
    assert args.attention_config.backend != "TRTLLM"
    assert engine["attention_backend"] == "TRTLLM"
    assert engine["sparse_attention"] is True
    assert engine["quant_attention"] is False


def test_engine_line_shows_the_quantization_a_checkpoint_declares():
    # The server config leaves quant_config unset; the checkpoint declares NVFP4 for the first
    # transformer and FP8 for the second.
    pipeline = _Pipeline(
        torch.bfloat16,
        quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4),
        model_configs={
            "transformer": SimpleNamespace(quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4)),
            "transformer_2": SimpleNamespace(quant_config=QuantConfig(quant_algo=QuantAlgo.FP8)),
        },
    )
    pipeline.transformer_components = ["transformer", "transformer_2"]
    pipeline.transformer_2 = torch.nn.Linear(2, 2).to(torch.bfloat16)
    with patch.object(executor_module.logger, "info") as info:
        _executor(VisualGenArgs(), pipeline)._log_engine()
    [engine] = _lines(info, "visual_gen_engine: ")
    assert engine["quant_algo"] == "NVFP4"
    assert engine["quant_algos"] == {"transformer": "NVFP4", "transformer_2": "FP8"}


@pytest.mark.parametrize(
    ("loops", "completed", "total"),
    [
        ([[49, 49]], 49, 49),
        ([[20, 49]], 20, 49),
        ([], 0, 0),
        ([[3, 3], [5, 5]], 8, 8),
        ([[3, 3], [1, None]], 4, None),
    ],
    ids=["complete", "stopped", "never_started", "two_loops", "unsized_loop_stopped"],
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
        "schema_version": 1,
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
        "from_output": False,
    }
    # The prompt never reaches the line.
    assert "a prompt" not in info.call_args_list[0].args[0]


class _RunPipeline(_Pipeline):
    """Runs a request like Wan I2V: 16 frames asked for come back as 17, at its own 16 FPS."""

    default_generation_params = {}
    extra_param_specs = {}
    _warmed_up_shapes = set()

    def __init__(self, fail=False, frame_rate=16.0):
        super().__init__(torch.bfloat16)
        self.fail = fail
        self.frame_rate = frame_rate

    def prepare_request(self, req):
        pass

    def request_warmup_cache_key(self, req):
        return (None,)

    def run_inference(self, req):
        self.denoise_progress.append([3, 3])
        if self.fail:
            raise RuntimeError("decode failed")
        batch = sum(req.batch_info.sample_counts) if req.batch_info else 1
        return PipelineOutput(
            video=torch.zeros(batch, 17, 48, 64, 3, dtype=torch.uint8), frame_rate=self.frame_rate
        )

    def classify_request_failure(self, exc):
        return None


def _run(
    pipeline: "_RunPipeline", request: DiffusionRequest
) -> tuple[list[dict[str, Any]], list[Any]]:
    executor = _executor(VisualGenArgs(), pipeline)
    executor.rank = 0
    executor.device_id = 0
    executor.in_client_process = True
    executor.response_queue = queue.Queue()
    executor.memory_monitor = SimpleNamespace(report_error=lambda exc: None)
    with patch.object(executor_module.logger, "info") as info:
        executor._run_request(request)
    responses = []
    while not executor.response_queue.empty():
        response = executor.response_queue.get_nowait()
        if response.output is not None:
            response.output.to_tensor()  # takes the handed-off media back
        responses.append(response)
    assert executor._output_media is None and pipeline.denoise_progress is None
    return _lines(info, "visual_gen_denoise: "), responses


_ASKED = dict(width=32, height=32, num_frames=16, frame_rate=24.0, num_inference_steps=3)


@pytest.mark.parametrize("merged", [False, True], ids=["single", "merged_batch"])
def test_denoise_line_records_the_media_each_request_got_back(merged):
    """The line gives the size, frames and FPS of the output, not the ones the request asked
    for, for every request of a merged call."""
    request = DiffusionRequest(
        request_id=3,
        prompt=["a", "b"] if merged else ["a"],
        params=VisualGenParams(seed=1, **_ASKED),
        batch_info=BatchInfo(request_ids=(3, 4), sample_counts=(1, 1), seeds=(1, 9))
        if merged
        else None,
    )
    lines, responses = _run(_RunPipeline(), request)
    expected_ids = [(3, 1), (4, 9)] if merged else [(3, 1)]
    assert [(line["request_id"], line["seed"]) for line in lines] == expected_ids
    for line in lines:
        assert (line["width"], line["height"], line["num_frames"], line["fps"]) == (
            64,
            48,
            17,
            16.0,
        )
        assert line["from_output"] is True
        assert (line["completed"], line["total"], line["loops"]) == (3, 3, 1)
    # The record is read before the handoff and leaves the media the client gets as it was.
    assert [tuple(r.output.video.shape) for r in responses] == [(1, 17, 48, 64, 3)] * len(lines)


def test_a_denoise_record_that_fails_is_a_warning_and_the_request_completes():
    request = DiffusionRequest(request_id=6, prompt=["a"], params=VisualGenParams(seed=2, **_ASKED))
    with (
        patch.object(DiffusionExecutor, "_log_denoise", side_effect=TypeError("bad field")),
        patch.object(executor_module.logger, "warning") as warning,
    ):
        lines, responses = _run(_RunPipeline(), request)
    # _run checks that the per-request state was reset.
    assert lines == []
    [response] = responses
    assert response.error_msg is None and response.output is not None
    assert "visual_gen_denoise not written" in warning.call_args.args[0]


def test_an_engine_record_that_fails_is_a_warning_and_the_load_completes(monkeypatch):
    pipeline = SimpleNamespace(
        default_generation_params={},
        extra_param_specs={},
        supports_image_edit=False,
        supports_dynamic_batching=False,
        ref_slot_specs={},
    )

    class Loader:
        def __init__(self, args, device):
            pass

        def load(self, skip_warmup):
            return pipeline

    barriers = []
    monkeypatch.setattr(executor_module, "PipelineLoader", Loader)
    monkeypatch.setattr(executor_module.dist, "barrier", lambda: barriers.append(True))
    executor = DiffusionExecutor.__new__(DiffusionExecutor)
    executor.rank = 0
    executor.device_id = 0
    executor.memory_monitor = SimpleNamespace(
        startup=contextlib.nullcontext,
        claim_weights=lambda pipeline: None,
        arm=lambda: None,
        release=lambda: None,
    )
    executor.visual_gen_args = VisualGenArgs()
    executor.response_queue = queue.Queue()
    with (
        patch.object(DiffusionExecutor, "_log_engine", side_effect=AttributeError("no config")),
        patch.object(executor_module.logger, "warning") as warning,
    ):
        executor._load_pipeline()
    assert barriers == [True]
    assert executor.response_queue.get_nowait().output["status"] == "READY"
    assert "visual_gen_engine not written" in warning.call_args.args[0]


def test_denoise_line_after_a_failure_gives_the_requested_values():
    request = DiffusionRequest(request_id=5, prompt=["a"], params=VisualGenParams(seed=2, **_ASKED))
    lines, responses = _run(_RunPipeline(fail=True), request)
    [line] = lines
    assert (line["width"], line["height"], line["num_frames"], line["fps"]) == (32, 32, 16, 24.0)
    assert line["from_output"] is False
    assert (line["completed"], line["total"]) == (3, 3)
    [response] = responses
    assert response.error_msg == "decode failed"


def test_denoise_line_keeps_the_requested_fps_when_the_output_has_none():
    # The save falls back to the requested rate too, so the line matches the download.
    request = DiffusionRequest(request_id=6, prompt=["a"], params=VisualGenParams(seed=2, **_ASKED))
    [line], _ = _run(_RunPipeline(frame_rate=None), request)
    assert (line["width"], line["height"], line["num_frames"], line["fps"]) == (64, 48, 17, 24.0)
    assert line["from_output"] is True


def test_denoise_line_of_a_request_whose_handoff_failed_gives_the_requested_values():
    """In a merged call, the request whose handoff fails gets an error and a line with its
    requested values; the other request's line still reads its output."""
    request = DiffusionRequest(
        request_id=3,
        prompt=["a", "b"],
        params=VisualGenParams(seed=1, **_ASKED),
        batch_info=BatchInfo(request_ids=(3, 4), sample_counts=(1, 1), seeds=(1, 9)),
    )
    to_handle = PipelineOutput.to_handle
    calls = []

    def second_handoff_fails(output, local=False):
        calls.append(output)
        if len(calls) == 2:
            raise RuntimeError("handoff failed")
        to_handle(output, local=local)

    with patch.object(PipelineOutput, "to_handle", second_handoff_fails):
        lines, responses = _run(_RunPipeline(), request)
    by_id = {line["request_id"]: line for line in lines}
    assert (by_id[3]["num_frames"], by_id[3]["fps"], by_id[3]["from_output"]) == (17, 16.0, True)
    assert (by_id[4]["num_frames"], by_id[4]["fps"], by_id[4]["from_output"]) == (16, 24.0, False)
    assert [(r.request_id, r.error_msg) for r in responses] == [(3, None), (4, "handoff failed")]


def test_request_line_maps_the_job_to_its_engine_request():
    handle = SimpleNamespace(request_id=7)
    with patch.object(serving_videos.logger, "info") as info:
        serving_videos._log_engine_request("video_abc", handle)
    assert _lines(info, "visual_gen_request: ") == [
        {"job_id": "video_abc", "request_id": 7, "schema_version": 1}
    ]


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


def test_args_record_covers_every_settings_field() -> None:
    # A new VisualGenArgs field must be logged or named here as kept out.
    kept_out = {"model", "revision", "runtime_lora_config"}
    logged = set(executor_module._LOGGED_ARGS_FIELDS)
    assert not logged & kept_out
    assert logged | kept_out == set(VisualGenArgs.model_fields)


def test_args_record_without_lora():
    record = executor_module.visual_gen_args_log_record(VisualGenArgs())
    assert record["runtime_lora_enabled"] is False
    assert record["pipeline_config"] == 0


def test_args_record_keeps_free_text_of_typed_configs_out():
    sentinel = "/sentinel/checkpoint-dir/blocks.0.attn"
    args = VisualGenArgs(
        quant_config=QuantConfig(
            quant_algo=QuantAlgo.FP8,
            exclude_modules=[sentinel, "*.proj_out"],
            mamba_ssm_cache_dtype=sentinel,
            clamp_val=[-1.0, 1.0],
        ),
        compilation_config={"resolutions": [[768, 1344]], "num_frames": [124]},
    )
    record = executor_module.visual_gen_args_log_record(args)
    assert "sentinel" not in json.dumps(record, sort_keys=True)
    quant = record["quant_config"]
    # Values from a fixed set and numbers show as they are.
    assert (quant["quant_algo"], quant["clamp_val"]) == ("FP8", [-1.0, 1.0])
    # A list of free-form patterns shows as its length, and free-form text as hidden.
    assert quant["exclude_modules"] == 2
    assert quant["mamba_ssm_cache_dtype"] == executor_module._LOG_HIDDEN
    assert record["compilation_config"]["resolutions"] == [[768, 1344]]
    assert record["compilation_config"]["num_frames"] == [124]


class _StepPipeline(BasePipeline):
    """A ``BasePipeline`` built without ``__init__``: enough state for the shared loop on CPU."""


class _AddScheduler:
    def step(self, model_output, timestep, sample, return_dict=False):
        return (sample + model_output,)


def _step_pipeline() -> "_StepPipeline":
    pipeline = object.__new__(_StepPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.pipeline_config = SimpleNamespace(visual_gen_mapping=None)
    pipeline.cache_accelerator = None
    pipeline._is_warmup = False
    pipeline._profiler = VisualGenProfiler()
    pipeline.denoise_progress = []
    return pipeline


def _denoise(
    pipeline: "_StepPipeline", num_steps: int = 3, fail_at: Optional[int] = None
) -> torch.Tensor:
    def forward_fn(latents, extra_streams, step_index, timestep, embeds, extras):
        if step_index == fail_at:
            raise RuntimeError("step failed")
        return torch.ones_like(latents)

    return pipeline.denoise(
        latents=torch.zeros(1, 2),
        scheduler=_AddScheduler(),
        prompt_embeds=torch.zeros(1, 2),
        guidance_scale=1.0,
        forward_fn=forward_fn,
        timesteps=torch.arange(num_steps, 0, -1, dtype=torch.float32),
    )


@pytest.mark.parametrize(
    ("fail_at", "completed"), [(None, 3), (1, 1)], ids=["complete", "fails_on_step_two"]
)
def test_shared_denoise_loop_records_the_steps_it_completed(fail_at, completed):
    pipeline = _step_pipeline()
    if fail_at is None:
        assert torch.equal(_denoise(pipeline), torch.full((1, 2), 3.0))
    else:
        with pytest.raises(RuntimeError, match="step failed"):
            _denoise(pipeline, fail_at=fail_at)
    assert pipeline.denoise_progress == [[completed, 3]]
    request = DiffusionRequest(
        request_id=5, prompt=["p"], params=VisualGenParams(num_inference_steps=3, seed=2)
    )
    with patch.object(executor_module.logger, "info") as info:
        _executor(VisualGenArgs(), pipeline)._log_denoise(request)
    [line] = _lines(info, "visual_gen_denoise: ")
    assert (line["completed"], line["total"], line["loops"]) == (completed, 3, 1)


def test_own_denoise_loops_record_their_steps_once_each():
    pipeline = _step_pipeline()
    # A loop of its own over the step helper, over a generator, which has no length.
    for _ in pipeline._profile_denoise_steps(t for t in (1000, 757, 522)):
        pass
    # A loop of its own over enumerate(), as the Cosmos3 sim chunks run without a profiler.
    for _ in pipeline._count_denoise_steps(enumerate(range(4)), 4):
        pass
    _denoise(pipeline)
    assert pipeline.denoise_progress == [[3, 3], [4, 4], [3, 3]]


def _steps_taken(
    pipeline: "_StepPipeline", timesteps: Iterable[int], stop_after: Optional[int] = None
) -> list[tuple[int, Optional[int]]]:
    """Run ``_profile_denoise_steps`` over a generator; return what each step consumed and
    published, as (items the generator had yielded, published denoise step)."""
    taken = []
    published = []
    pipeline._publish_denoise_step = published.append

    def generator():
        for t in timesteps:
            taken.append(t)
            yield t

    trace = []
    for i, _ in pipeline._profile_denoise_steps(generator()):
        trace.append((len(taken), published[-1]))
        if i == stop_after:
            break
    return trace


@pytest.mark.parametrize("stop_after", [None, 1], ids=["runs_out", "stops_early"])
def test_recording_progress_does_not_change_how_a_loop_runs(stop_after):
    """A loop over steps without a length runs the same with and without the work log:
    one step taken at a time, and no step count published. Its total is known once it runs
    out; a loop that stops early keeps it unknown."""
    logged = _step_pipeline()
    unlogged = _step_pipeline()
    unlogged.denoise_progress = None
    timesteps = (1000, 757, 522)
    trace = _steps_taken(logged, timesteps, stop_after)
    assert trace == _steps_taken(unlogged, timesteps, stop_after)
    assert trace[0] == (1, None)
    if stop_after is None:
        assert logged.denoise_progress == [[3, 3]]
    else:
        assert logged.denoise_progress == [[1, None]]


def test_denoise_outside_a_request_records_nothing():
    pipeline = _step_pipeline()
    pipeline.denoise_progress = None
    _denoise(pipeline)
    assert pipeline.denoise_progress is None

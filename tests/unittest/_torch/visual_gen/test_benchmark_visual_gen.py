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
"""Reference handling in the --workload loader."""

import asyncio
import base64
import gc
import hashlib
import json
import os
import subprocess
import threading
import time
import unittest.mock
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Awaitable, Callable, Optional

import pytest
from aiohttp import web

import tensorrt_llm.serve.scripts.benchmark_visual_gen as bvg
from tensorrt_llm.serve.api.visual_gen.metrics import (
    build_visual_gen_server_timings,
    build_visual_gen_timing_headers,
)
from tensorrt_llm.serve.scripts.benchmark_visual_gen import (
    CLIENT_STAGE_TIMING_FIELDS,
    REFERENCE_KEYS,
    SCALAR_PARAM_FIELDS,
    SERVER_TIMING_FIELDS,
    VisualGenBenchResult,
    VisualGenRequestRecord,
    _apply_metadata,
    _discard_media_file,
    _encoder_params,
    _extract_x264_sei_options,
    _make_record,
    _output_rate,
    _paced,
    _record_server_timings,
    _stream_media_with_fsync,
    _validate_execution_options,
    _validate_video_artifact,
    benchmark,
    build_arg_parser,
    build_payload,
    build_visual_gen_result,
    load_workload,
    run_pre_benchmark,
)

pytestmark = pytest.mark.cpu_only

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO7Z4h8AAAAASUVORK5CYII="
)
_REAL_X264_MP4 = Path(__file__).parent / "test_data" / "cosmos3_v2v_ref_9f_bframes.mp4"


@pytest.fixture(autouse=True)
def _no_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(var, raising=False)


def _args(*argv):
    """Real parser, so a test sees the defaults a user gets."""
    return build_arg_parser().parse_args(list(argv))


def _workload(backend="openai-videos", **item):
    doc = {
        "backend": backend,
        "common_params": {"width": 64, "height": 64},
        "requests": [
            dict({"prompt": "p"}, **item)
            if "prompt_file" not in item
            else {k: v for k, v in item.items()}
        ],
    }
    return load_workload(_args("--workload", json.dumps(doc)))


def test_backend_is_required_from_one_of_the_two_sources():
    """No default: it picks the route, and a dual-mode checkpoint answers either."""
    with pytest.raises(ValueError, match="backend is required"):
        load_workload(_args("--workload", json.dumps({"requests": [{"prompt": "p"}]})))


def test_cli_fields_are_the_documents_common_params():
    """The flags are generated from VisualGenParams, so they cannot drift from it."""
    workload = load_workload(
        _args(
            "--backend",
            "openai-videos",
            "--width",
            "64",
            "--height",
            "64",
            "--requests",
            '[{"prompt": "p"}]',
        )
    )
    request = workload.requests[0]

    assert request.model_dump(exclude_unset=True) == {"prompt": "p", "width": 64, "height": 64}
    assert {"width", "height", "num_frames", "frame_rate"} <= set(SCALAR_PARAM_FIELDS)


def test_cli_requests_override_the_fields_per_key():
    """--requests is the document's own list, so it overlays common_params as usual."""
    workload = load_workload(
        _args(
            "--backend",
            "openai-videos",
            "--width",
            "1280",
            "--height",
            "720",
            "--seed",
            "42",
            "--num-frames",
            "81",
            "--requests",
            json.dumps([{"prompt": "a fox"}, {"prompt": "a cat", "width": 720, "height": 1280}]),
        )
    )

    requests = [request.model_dump() for request in workload.requests]
    assert [r["prompt"] for r in requests] == ["a fox", "a cat"]
    assert requests[0]["width"] == 1280
    assert requests[1]["width"] == 720
    # From common_params, so the override does not drop the rest.
    assert [r["num_frames"] for r in requests] == [81, 81]


def test_cli_spelling_resolves_to_the_document_spelling(reference_file):
    """The CLI is another way to write the document, so both must land identically."""
    fields = {
        "width": 1280,
        "height": 720,
        "num_frames": 81,
        "frame_rate": 16.0,
        "num_inference_steps": 40,
        "guidance_scale": 4.0,
        "seed": 42,
        "max_sequence_length": 512,
        "negative_prompt": "blurry",
        "extra_params": {"output_type": "video"},
    }
    request = {
        "prompt": "a red fox",
        "image_reference": {"content": str(reference_file), "format": "path"},
    }
    argv = ["--backend", "openai-videos", "--requests", json.dumps([request])]
    for key, value in fields.items():
        argv += [
            f"--{key.replace('_', '-')}",
            json.dumps(value) if key == "extra_params" else str(value),
        ]

    from_document = load_workload(
        _args(
            "--workload",
            json.dumps(
                {"backend": "openai-videos", "common_params": fields, "requests": [request]}
            ),
        )
    ).requests[0]
    from_cli = load_workload(_args(*argv)).requests[0]

    assert from_cli == from_document


@pytest.mark.parametrize(
    "key, value",
    [("prompt", "p"), ("prompt_file", "p.json"), ("image_reference", "r.png")],
)
def test_a_request_only_key_in_common_params_is_rejected(key, value):
    """Each names what one generation is given, so spreading it over every request
    would describe a run nobody asked for."""
    doc = {
        "backend": "openai-videos",
        "common_params": {key: value},
        "requests": [{"prompt": "p"}],
    }
    with pytest.raises(ValueError, match="belongs to a request"):
        load_workload(_args("--workload", json.dumps(doc)))


def test_cli_needs_its_requests_list_just_as_a_file_does():
    """The CLI is the same document, so it cannot skip the key a file must state."""
    with pytest.raises(ValueError, match="requests\n  Field required"):
        load_workload(_args("--backend", "openai-videos", "--width", "64"))


def test_document_and_cli_request_are_alternatives():
    """Combining them would need a precedence rule per field."""
    doc = json.dumps({"backend": "openai-videos", "requests": [{"prompt": "p"}]})
    with pytest.raises(ValueError, match="alternatives"):
        load_workload(_args("--workload", doc, "--width", "64"))


@pytest.fixture
def action_file(tmp_path):
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]))
    return path


def test_action_file_resolves_into_the_parameter_the_pipeline_reads(action_file):
    """The server takes only the keys the pipeline declares, so the locator cannot go out."""
    request = _workload(extra_params={"action_file": str(action_file)}).requests[0]

    assert request.extra_params == {"action": [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]}
    assert request._original["action_file"] == str(action_file)


def test_action_file_is_recorded_by_locator(action_file):
    """A trajectory is hundreds of literals; the record names the file it came from."""
    workload = _workload(extra_params={"action_file": str(action_file)})
    request = workload.requests[0]
    payload = build_payload(request, workload.backend, "m", "path", None)

    assert _make_record(0, request, payload).action_file == str(action_file)


def test_action_and_action_file_are_alternatives(action_file):
    """Combining them would need a precedence rule."""
    with pytest.raises(ValueError, match="not both"):
        _workload(extra_params={"action": [[0.0]], "action_file": str(action_file)})


def test_a_ragged_trajectory_fails_at_load(tmp_path):
    """[T, D] is a rectangle; a jagged one reaches the pipeline as a shape error mid-run."""
    path = tmp_path / "ragged.json"
    path.write_text(json.dumps([[0.0, 1.0], [2.0]]))

    with pytest.raises(ValueError, match=r"\[T, D\]"):
        _workload(extra_params={"action_file": str(path)})


@pytest.fixture
def reference_file(tmp_path):
    path = tmp_path / "ref.png"
    path.write_bytes(PNG)
    return path


@pytest.mark.parametrize("slot", REFERENCE_KEYS)
def test_a_path_reference_goes_out_as_a_path(slot, reference_file):
    """Reading it here would fold the transfer into the measured request."""
    resolved = str(reference_file.resolve())
    request = _workload(**{slot: {"content": str(reference_file), "format": "path"}}).requests[0]

    assert getattr(request, slot).model_dump() == {
        "content": resolved,
        "format": "path",
        "role": None,
    }
    assert request._original[slot] == resolved


@pytest.mark.parametrize("slot", REFERENCE_KEYS)
def test_typed_object_passes_through(slot):
    """The wire form MediaReferenceItem declares, including a role, is untouched."""
    typed = {"content": "aGk=", "format": "base64", "role": "first_frame"}
    request = _workload(**{slot: typed}).requests[0]

    assert getattr(request, slot).model_dump() == typed
    assert request._original[slot] == "<base64>"


def test_a_list_of_references_stays_a_list(reference_file):
    """Dropping one would condition the generation on less than the document said."""
    workload = _workload(
        image_reference=[
            {"content": str(reference_file), "format": "path", "role": "first_frame"},
            {"content": "aGk=", "format": "base64", "role": "last_frame"},
        ]
    )
    payload = build_payload(workload.requests[0], workload.backend, "m", "path", None)

    assert [item["role"] for item in payload["image_reference"]] == ["first_frame", "last_frame"]
    assert [item["format"] for item in payload["image_reference"]] == ["path", "base64"]
    assert (
        workload.requests[0]._original["image_reference"] == f"{reference_file.resolve()}, <base64>"
    )


@pytest.mark.parametrize("slot", REFERENCE_KEYS)
def test_record_holds_the_locator_not_the_bytes(slot, reference_file):
    """A reference video is tens of MB; copying it per record dwarfs the result."""
    workload = _workload(**{slot: {"content": str(reference_file), "format": "path"}})
    request = workload.requests[0]
    payload = build_payload(request, workload.backend, "m", "path", None)
    record = _make_record(0, request, payload)

    assert slot not in record.params
    assert getattr(record, slot) == str(reference_file.resolve())
    assert payload[slot]["content"] == str(reference_file.resolve())


@pytest.mark.parametrize(
    "backend, field, value",
    [
        ("openai-images", "num_frames", 81),
        ("openai-images", "video_reference", {"content": "aGk=", "format": "base64"}),
        ("openai-videos", "num_images_per_prompt", 4),
    ],
    ids=["frames-on-image", "video-ref-on-image", "n-on-video"],
)
def test_a_field_the_route_cannot_carry_fails_at_load(backend, field, value):
    """The wire model has no slot, so the run would measure something else.

    images_per_second counted a batch size the request never sent.
    """
    with pytest.raises(ValueError, match="Extra inputs are not permitted") as excinfo:
        _workload(backend=backend, **{field: value})

    assert field in str(excinfo.value)


def test_images_per_second_counts_the_batch():
    """The rate reads the payload, where the batch size is spelled 'n'."""
    workload = _workload(backend="openai-images", num_images_per_prompt=4)
    payload = build_payload(workload.requests[0], workload.backend, "m", "url", None)
    record = _make_record(0, workload.requests[0], payload)
    record.success = True

    assert payload["n"] == 4
    assert _output_rate([record], workload.backend, 10.0) == ("images_per_second", 0.4)


def test_image_edits_requires_its_reference():
    """/v1/images/edits has a required 'image'; without one the run 422s."""
    with pytest.raises(ValueError, match="image_reference\n  Field required"):
        _workload(backend="openai-image-edits")


def test_missing_reference_fails_before_the_run(tmp_path):
    with pytest.raises(ValueError, match="cannot read video_reference"):
        _workload(video_reference={"content": str(tmp_path / "absent.mp4"), "format": "path"})


@pytest.mark.parametrize(
    "contents, expected",
    [
        ('{"prompt": "a flat prompt", "model_mode": "text2video"}', "a flat prompt"),
        ("  plain text, not json  ", "plain text, not json"),
    ],
    ids=["object-with-prompt", "plain-text"],
)
def test_prompt_file_shapes(tmp_path, contents, expected):
    """The shapes Cosmos3 prompt files come in."""
    path = tmp_path / "p.json"
    path.write_text(contents)

    assert _workload(prompt_file=str(path)).requests[0].prompt == expected


def test_structured_caption_is_serialized(tmp_path):
    """An object with no 'prompt' is a caption; the example sends it as JSON."""
    caption = {"subjects": "a cat", "fps": 24}
    path = tmp_path / "caption.json"
    path.write_text(json.dumps(caption))

    assert json.loads(_workload(prompt_file=str(path)).requests[0].prompt) == caption


def test_a_caption_under_the_prompt_key_is_serialized(tmp_path):
    """The shape the Cosmos3 action prompts ship: the caption nested under 'prompt'."""
    caption = {"cinematography": {"framing": "ego"}, "fps": 5.0}
    path = tmp_path / "action.json"
    path.write_text(json.dumps({"model_mode": "video2video", "prompt": caption}))

    assert json.loads(_workload(prompt_file=str(path)).requests[0].prompt) == caption


def test_a_prompt_that_is_neither_text_nor_caption_fails_at_load(tmp_path):
    """The message names the type, so the file is what gets fixed."""
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"prompt": 42}))

    with pytest.raises(ValueError, match="int 'prompt'"):
        _workload(prompt_file=str(path))


def test_prompt_file_records_where_the_prompt_came_from(tmp_path):
    """The document cites a file, so the record has to name it, not just its text."""
    path = tmp_path / "p.txt"
    path.write_text("from a file")
    workload = _workload(prompt_file=str(path))
    request = workload.requests[0]
    payload = build_payload(request, workload.backend, "m", "path", None)

    assert _make_record(0, request, payload).prompt_file == str(path.resolve())


def test_prompt_and_prompt_file_together_is_rejected(tmp_path):
    """Which one a run measured would come down to a precedence rule."""
    path = tmp_path / "p.txt"
    path.write_text("from a file")
    with pytest.raises(ValueError, match="not both"):
        _workload(prompt="inline", prompt_file=str(path))


def test_missing_prompt_file_fails_before_the_run(tmp_path):
    with pytest.raises(ValueError, match="cannot read prompt_file"):
        _workload(prompt_file=str(tmp_path / "absent.json"))


def test_an_unreported_optional_timing_is_null_not_zero():
    """The video route omits Server-Timing 'total' when the job has no arrival stamp.

    Zero-filling that series would publish the absence as a measured zero.
    """
    records = [
        VisualGenRequestRecord(
            index=i,
            prompt="p",
            params={},
            success=True,
            client_e2e=1.0,
            client_gen=0.9,
            server_gen=0.8,
            server_denoise=0.7,
            server_e2e=None,
        )
        for i in range(3)
    ]
    result = build_visual_gen_result(
        backend="openai-videos",
        model="m",
        duration=10.0,
        records=records,
        selected_percentiles=[50.0, 99.0],
        config={},
        save_detailed=True,
    )

    assert result["timings"]["server_e2e"] is None
    assert result["timings"]["server_gen"]["mean"] == pytest.approx(0.8)
    assert result["e2e_latency"]["mean"] == pytest.approx(1.0)


def test_the_result_states_which_shape_it_is():
    """A stored result is read long after the run, by a reader holding both shapes."""
    result = build_visual_gen_result(
        backend="openai-images",
        model="m",
        duration=1.0,
        records=[
            VisualGenRequestRecord(index=0, prompt="p", params={}, success=True, client_e2e=1.0)
        ],
        selected_percentiles=[50.0],
        config={},
        save_detailed=False,
    )

    # The literal, not the constant: consumers gate on 2, so bumping it here
    # without them is what this catches.
    assert result["schema_version"] == 2


def test_pacing_is_off_at_the_default_rate():
    """--request-rate defaults to inf, which dispatches without an interval."""

    slept = []

    async def collect(rate, burstiness=1.0):
        with unittest.mock.patch("asyncio.sleep", side_effect=lambda d: slept.append(d)):
            return [index async for index in _paced(4, rate, burstiness)]

    assert asyncio.run(collect(float("inf"))) == [0, 1, 2, 3]
    assert slept == []
    with pytest.raises(ValueError, match="--burstiness must be positive"):
        asyncio.run(collect(2.0, burstiness=0.0))


def test_a_phase_the_pipeline_does_not_time_is_null():
    """pre_denoise and post_denoise are 0.0 when unmeasured, and a phase that ran is not."""
    from types import SimpleNamespace

    def parse(pre, post):
        timings = build_visual_gen_server_timings(
            SimpleNamespace(generation=1.0, pre_denoise=pre, denoise=0.7, post_denoise=post),
            total=1.1,
        )
        record = VisualGenRequestRecord(index=0, prompt="p", params={}, success=True)
        _record_server_timings(build_visual_gen_timing_headers(timings), record)
        return {name: getattr(record, name) for name in SERVER_TIMING_FIELDS}

    assert parse(0.2, 0.1)["server_pre_denoise"] == pytest.approx(0.2)
    assert parse(0.2, 0.1)["server_post_denoise"] == pytest.approx(0.1)
    unmeasured = parse(0.0, 0.0)
    assert unmeasured["server_pre_denoise"] is None
    assert unmeasured["server_post_denoise"] is None
    assert unmeasured["server_gen"] == pytest.approx(1.0)


def _result(backend, *, save_detailed, num_gpus):
    record = VisualGenRequestRecord(index=0, prompt="p", params={}, success=True)
    record.end = 1.0
    record.client_e2e = 1.0
    return build_visual_gen_result(
        backend=backend,
        model="m",
        duration=1.0,
        records=[record],
        selected_percentiles=[50.0],
        config={},
        save_detailed=save_detailed,
        num_gpus=num_gpus,
    )


def test_a_key_the_run_has_no_value_for_is_absent_rather_than_null():
    """A reader tells "this run had no such thing" from "nothing reported it" by
    presence, so the optional keys are dropped rather than emitted as null."""
    plain = _result("openai-images", save_detailed=False, num_gpus=None)

    for absent in ("gen_latency", "per_gpu_throughput", "timings", "requests", "frames_per_second"):
        assert absent not in plain, absent
    assert "images_per_second" in plain
    # A series nothing reported is null, which is not the same as an absent key.
    assert "e2e_latency" in plain


def test_every_result_field_carries_a_description():
    """The models are where the result's fields are documented, so a field that
    reaches the file without one has nowhere a reader can look it up."""
    for model in (VisualGenBenchResult, VisualGenRequestRecord):
        undocumented = [name for name, spec in model.model_fields.items() if not spec.description]
        assert not undocumented, f"{model.__name__}: {undocumented}"


def test_metadata_cannot_restate_a_result_field():
    """The partial-run check reads completed and total_requests back out of this
    dict, so overwriting both would report a failed run as a clean one."""
    result = {"completed": 7, "total_requests": 8}

    with pytest.raises(ValueError, match="would overwrite the run's own 'completed'"):
        _apply_metadata(result, ["completed=8", "total_requests=8"])

    assert result["completed"] == 7


def test_metadata_annotates_the_result():
    result = {"completed": 8}
    _apply_metadata(result, ["version=0.3.3", " tp = 1 "])

    assert result == {"completed": 8, "version": "0.3.3", "tp": "1"}


def test_x264_flags_forwarded_in_video_payload() -> None:
    args = _args("--x264-preset", "ultrafast", "--x264-crf", "18", "--format", "mp4")
    _validate_execution_options(args, "openai-videos")
    request = _workload().requests[0]

    with_x264 = build_payload(
        request,
        "openai-videos",
        "m",
        "file",
        "mp4",
        encoder_params=_encoder_params(args),
    )
    without_x264 = build_payload(request, "openai-videos", "m", "file", "mp4")

    assert with_x264["x264_preset"] == "ultrafast"
    assert with_x264["x264_crf"] == 18
    assert "x264_preset" not in without_x264
    assert "x264_crf" not in without_x264


@pytest.mark.parametrize(
    "backend, argv, match",
    [
        ("openai-images", ["--x264-preset", "ultrafast"], "apply only to 'openai-videos'"),
        ("openai-videos", ["--x264-crf", "52"], "Invalid x264 options"),
        ("openai-videos", ["--x264-crf", "-1"], "Invalid x264 options"),
        (
            "openai-videos",
            ["--x264-preset", "ultrafast", "--format", "avi"],
            "incompatible with --format 'avi'",
        ),
        (
            "openai-images",
            ["--fsync-media", "--response-format", "file", "--output-media-dir", "/tmp/out"],
            "--fsync-media applies only to 'openai-videos'",
        ),
        (
            "openai-videos",
            ["--fsync-media", "--response-format", "path", "--output-media-dir", "/tmp/out"],
            "--fsync-media requires --response-format file",
        ),
        (
            "openai-videos",
            ["--fsync-media", "--response-format", "file"],
            "--fsync-media requires --output-media-dir",
        ),
    ],
    ids=[
        "x264-on-image",
        "crf-too-high",
        "crf-negative",
        "x264-with-avi",
        "fsync-on-image",
        "fsync-with-path",
        "fsync-without-dir",
    ],
)
def test_execution_options_validation(backend: str, argv: list[str], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _validate_execution_options(_args(*argv), backend)


def test_warmup_requests_merge_common_params_and_validate(tmp_path: Path) -> None:
    prompt_file = tmp_path / "warmup.txt"
    prompt_file.write_text("warmup prompt")
    doc = {
        "backend": "openai-videos",
        "common_params": {"width": 1280, "height": 720, "num_frames": 81},
        "warmup_requests": [
            {"prompt_file": "warmup.txt", "seed": 11},
            {"prompt": "warmup-shape-2", "width": 720, "height": 1280, "seed": 13},
        ],
        "requests": [{"prompt": "measured-0", "seed": 23}],
    }
    doc_path = tmp_path / "workload.json"
    doc_path.write_text(json.dumps(doc))

    workload = load_workload(_args("--workload", str(doc_path), "--num-requests", "3"))

    assert len(workload.requests) == 3
    assert len(workload.warmup_requests) == 2
    first = workload.warmup_requests[0].model_dump()
    second = workload.warmup_requests[1].model_dump()
    assert first["prompt"] == "warmup prompt"
    assert first["width"] == 1280
    assert first["seed"] == 11
    assert workload.warmup_requests[0]._original["prompt_file"] == str(prompt_file.resolve())
    assert (second["prompt"], second["width"], second["height"], second["num_frames"]) == (
        "warmup-shape-2",
        720,
        1280,
        81,
    )

    bad_doc = {
        **doc,
        "warmup_requests": [{"prompt": "w", "extra_params": {"output_type": "image"}}],
    }
    with pytest.raises(ValueError, match=r"warmup_requests\[0\]: extra_params\.output_type"):
        load_workload(_args("--workload", json.dumps(bad_doc)))


def _start_fake_video_server(
    content_handler: Callable[[web.Request, list[dict[str, Any]]], Awaitable[web.StreamResponse]],
) -> tuple[web.Application, list[dict[str, Any]]]:
    """Build an in-process fake /v1/videos server recording submitted payloads."""
    submitted: list[dict[str, Any]] = []
    polls: dict[str, int] = {}

    async def list_models(_request: web.Request) -> web.Response:
        return web.json_response({"data": [{"id": "test-model"}]})

    async def create_video(request: web.Request) -> web.Response:
        body = await request.json()
        job_id = f"vid-{len(submitted)}"
        submitted.append(body)
        polls[job_id] = 0
        return web.json_response({"id": job_id, "status": "queued"}, status=202)

    async def get_status(request: web.Request) -> web.Response:
        job_id = request.match_info["id"]
        polls[job_id] += 1
        statuses = {1: "generating", 2: "postprocessing"}
        status = statuses.get(polls[job_id], "completed")
        return web.json_response({"id": job_id, "status": status})

    async def get_content(request: web.Request) -> web.StreamResponse:
        return await content_handler(request, submitted)

    app = web.Application()
    app.router.add_get("/v1/models", list_models)
    app.router.add_post("/v1/videos", create_video)
    app.router.add_get("/v1/videos/{id}", get_status)
    app.router.add_get("/v1/videos/{id}/content", get_content)
    return app, submitted


async def _run_with_fake_video_server(
    content_handler: Callable[[web.Request, list[dict[str, Any]]], Awaitable[web.StreamResponse]],
    coro_factory: Callable[[str, list[dict[str, Any]]], Awaitable[Any]],
) -> Any:
    app, submitted = _start_fake_video_server(content_handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        port = runner.addresses[0][1]
        return await coro_factory(f"http://127.0.0.1:{port}", submitted)
    finally:
        await runner.cleanup()


def _timing_headers(
    generation: float = 0.8,
    pre_denoise: float = 0.1,
    denoise: float = 0.5,
    post_denoise: float = 0.2,
    total: float = 0.9,
) -> dict[str, str]:
    timings = build_visual_gen_server_timings(
        SimpleNamespace(
            generation=generation,
            pre_denoise=pre_denoise,
            denoise=denoise,
            post_denoise=post_denoise,
        ),
        total=total,
    )
    return build_visual_gen_timing_headers(timings)


async def _run_video_benchmark(
    base_url: str,
    workload: Any,
    *,
    response_format: str = "file",
    output_format: Optional[str] = "mp4",
    no_test_input: bool = True,
    output_media_dir: Optional[Path] = None,
    encoder_params: Optional[dict[str, Any]] = None,
    fsync_media: bool = False,
) -> tuple[list[VisualGenRequestRecord], float, list[VisualGenRequestRecord]]:
    warmup_records = await run_pre_benchmark(
        backend="openai-videos",
        base_url=base_url,
        model="test-model",
        workload=workload,
        response_format=response_format,
        output_format=output_format,
        no_test_input=no_test_input,
        request_timeout=30.0,
        poll_interval=0.001,
        output_media_dir=output_media_dir,
        encoder_params=encoder_params,
        fsync_media=fsync_media,
    )
    records, duration = await benchmark(
        backend="openai-videos",
        base_url=base_url,
        model="test-model",
        workload=workload,
        response_format=response_format,
        output_format=output_format,
        disable_tqdm=True,
        max_concurrency=1,
        no_test_input=True,
        request_timeout=30.0,
        poll_interval=0.001,
        request_rate=float("inf"),
        burstiness=1.0,
        output_media_dir=output_media_dir,
        encoder_params=encoder_params,
        fsync_media=fsync_media,
    )
    return records, duration, warmup_records


@pytest.mark.parametrize("fsync_media", [False, True], ids=["buffered-write", "fsync-media"])
def test_video_benchmark_with_warmups_and_stage_timings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fsync_media: bool
) -> None:
    monkeypatch.setattr(bvg.shutil, "which", lambda _name: None)
    clock = [0.0]
    monkeypatch.setattr(bvg, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    media_by_prompt = {
        "warmup-0": b"W" * 4096,
        "warmup-1": b"X" * 3072,
        "measured-0": b"A" * 8192,
        "measured-1": b"B" * 6144,
    }
    timings_by_prompt = {
        "warmup-0": (9.0, 1.0, 7.0, 1.0, 9.5),
        "warmup-1": (8.0, 1.0, 6.0, 1.0, 8.5),
        "measured-0": (1.0, 0.2, 0.5, 0.3, 1.1),
        "measured-1": (3.0, 0.4, 2.1, 0.5, 3.2),
    }
    seen_accept_encoding: list[str] = []

    async def content_handler(
        request: web.Request, submitted: list[dict[str, Any]]
    ) -> web.StreamResponse:
        idx = int(request.match_info["id"].split("-")[1])
        prompt = submitted[idx]["prompt"]
        clock[0] += 100.0 if prompt.startswith("warmup-") else 2.0
        data = media_by_prompt[prompt]
        seen_accept_encoding.append(request.headers.get("Accept-Encoding", ""))
        headers = {**_timing_headers(*timings_by_prompt[prompt]), "Content-Length": str(len(data))}
        response = web.StreamResponse(status=200, headers=headers)
        response.content_type = "video/mp4"
        await response.prepare(request)
        mid = len(data) // 2
        await response.write(data[:mid])
        await response.write(data[mid:])
        await response.write_eof()
        return response

    doc = {
        "backend": "openai-videos",
        "common_params": {"width": 64, "height": 64, "num_frames": 16},
        "warmup_requests": [
            {"prompt": "warmup-0", "seed": 11},
            {"prompt": "warmup-1", "seed": 13},
        ],
        "requests": [{"prompt": "measured-0", "seed": 23}, {"prompt": "measured-1", "seed": 29}],
    }
    workload = load_workload(_args("--workload", json.dumps(doc)))
    out_dir = tmp_path / "media"

    async def drive(
        base_url: str, submitted: list[dict[str, Any]]
    ) -> tuple[
        list[VisualGenRequestRecord],
        float,
        list[VisualGenRequestRecord],
        list[dict[str, Any]],
        int,
    ]:
        with unittest.mock.patch("os.fsync", wraps=os.fsync) as fsync_spy:
            records, duration, warmup_records = await _run_video_benchmark(
                base_url,
                workload,
                no_test_input=False,
                output_media_dir=out_dir,
                encoder_params={"x264_preset": "ultrafast", "x264_crf": 18},
                fsync_media=fsync_media,
            )
            return records, duration, warmup_records, submitted, fsync_spy.call_count

    records, duration, warmup_records, submitted, fsync_calls = asyncio.run(
        _run_with_fake_video_server(content_handler, drive)
    )

    assert [p["prompt"] for p in submitted] == ["warmup-0", "warmup-1", "measured-0", "measured-1"]
    assert all(p["x264_preset"] == "ultrafast" and p["x264_crf"] == 18 for p in submitted)
    assert list(out_dir.glob("*.part")) == []
    if fsync_media:
        assert seen_accept_encoding == ["identity"] * 4
        assert fsync_calls == 4
    else:
        assert fsync_calls == 0

    assert len(warmup_records) == 2
    for i, key in enumerate(("warmup-0", "warmup-1")):
        wpath = out_dir / f"warmup{i:04d}_0.mp4"
        assert warmup_records[i].success
        assert warmup_records[i].index == i
        assert warmup_records[i].output_paths == [str(wpath)]
        assert wpath.read_bytes() == media_by_prompt[key]
        expected_sha = hashlib.sha256(media_by_prompt[key]).hexdigest() if fsync_media else None
        assert warmup_records[i].sha256 == expected_sha

    for record in [*warmup_records, *records]:
        assert record.success
        assert 0.0 <= record.client_accepted <= record.client_gen <= record.client_terminal
        assert record.client_terminal <= record.client_e2e
        assert record.client_download == pytest.approx(record.client_e2e - record.client_terminal)
    for i, key in enumerate(("measured-0", "measured-1")):
        path = out_dir / f"{i:04d}_0.mp4"
        assert records[i].output_paths == [str(path)]
        assert path.read_bytes() == media_by_prompt[key]
        expected_sha = hashlib.sha256(media_by_prompt[key]).hexdigest() if fsync_media else None
        assert records[i].sha256 == expected_sha

    detailed = build_visual_gen_result(
        backend="openai-videos",
        model="test-model",
        duration=duration,
        records=records,
        selected_percentiles=[50.0],
        config={},
        save_detailed=True,
        warmup_records=warmup_records,
    )
    assert detailed["total_requests"] == 2
    assert detailed["completed"] == 2
    assert duration == pytest.approx(4.0)
    assert detailed["duration"] == pytest.approx(4.0)
    assert detailed["request_throughput"] == pytest.approx(2 / 4.0)
    assert [w["prompt"] for w in detailed["warmup"]] == ["warmup-0", "warmup-1"]
    assert detailed["timings"]["server_gen"]["mean"] == pytest.approx(2.0)
    assert detailed["timings"]["server_denoise"]["mean"] == pytest.approx(1.3)
    for field in CLIENT_STAGE_TIMING_FIELDS:
        expected_mean = sum(getattr(r, field) for r in records) / len(records)
        assert detailed["timings"][field]["mean"] == pytest.approx(expected_mean)
    for field in SERVER_TIMING_FIELDS:
        assert detailed["timings"][field] is not None

    summary_only = build_visual_gen_result(
        backend="openai-videos",
        model="test-model",
        duration=duration,
        records=records,
        selected_percentiles=[50.0],
        config={},
        save_detailed=False,
        warmup_records=warmup_records,
    )
    assert "warmup" not in summary_only

    image_detailed = _result("openai-images", save_detailed=True, num_gpus=None)
    assert "warmup" not in image_detailed
    for field in CLIENT_STAGE_TIMING_FIELDS:
        assert field not in image_detailed["timings"]


@pytest.mark.parametrize(
    "fsync_media, served_name, content_type, expected_ext",
    [
        (False, "vid-0.avi", "video/x-msvideo", ".avi"),
        (True, "vid-0.avi", "video/x-msvideo", ".avi"),
        (False, "vid-0.safetensors", "application/octet-stream", ".safetensors"),
        (True, "vid-0.safetensors", "application/octet-stream", ".safetensors"),
    ],
    ids=["buffered-avi", "fsync-avi", "buffered-safetensors", "fsync-safetensors"],
)
def test_content_disposition_sets_suffix_across_both_write_paths(
    tmp_path: Path,
    fsync_media: bool,
    served_name: str,
    content_type: str,
    expected_ext: str,
) -> None:
    payload_bytes = b"media-bytes"

    async def content_handler(
        request: web.Request, submitted: list[dict[str, Any]]
    ) -> web.StreamResponse:
        headers = {
            **_timing_headers(),
            "Content-Length": str(len(payload_bytes)),
            "Content-Disposition": f'attachment; filename="{served_name}"',
        }
        response = web.StreamResponse(status=200, headers=headers)
        response.content_type = content_type
        await response.prepare(request)
        await response.write(payload_bytes)
        await response.write_eof()
        return response

    out_dir = tmp_path / "media"

    async def drive(
        base_url: str, _submitted: list[dict[str, Any]]
    ) -> list[VisualGenRequestRecord]:
        records, _, _ = await _run_video_benchmark(
            base_url,
            _workload(),
            output_format="auto",
            no_test_input=True,
            output_media_dir=out_dir,
            fsync_media=fsync_media,
        )
        return records

    records = asyncio.run(_run_with_fake_video_server(content_handler, drive))
    expected_path = out_dir / f"0000_0{expected_ext}"
    assert records[0].success
    assert records[0].output_paths == [str(expected_path)]
    assert expected_path.read_bytes() == payload_bytes


@pytest.mark.parametrize(
    "declared_length, body, force_close, match",
    [
        ("100", b"short", True, "ClientPayloadError"),
        ("0", b"", False, "Empty media response body"),
    ],
    ids=["truncated", "empty"],
)
def test_fsync_media_rejects_bad_body_and_cleans_part(
    tmp_path: Path, declared_length: str, body: bytes, force_close: bool, match: str
) -> None:
    async def content_handler(
        request: web.Request, submitted: list[dict[str, Any]]
    ) -> web.StreamResponse:
        headers = {**_timing_headers(), "Content-Length": declared_length}
        response = web.StreamResponse(status=200, headers=headers)
        response.content_type = "video/mp4"
        if force_close:
            response.force_close()
        await response.prepare(request)
        if body:
            await response.write(body)
        await response.write_eof()
        return response

    out_dir = tmp_path / "media"

    async def drive(
        base_url: str, _submitted: list[dict[str, Any]]
    ) -> list[VisualGenRequestRecord]:
        records, _, _ = await _run_video_benchmark(
            base_url, _workload(), no_test_input=True, output_media_dir=out_dir, fsync_media=True
        )
        return records

    records = asyncio.run(_run_with_fake_video_server(content_handler, drive))

    assert not records[0].success
    assert match in (records[0].error or "")
    assert not (out_dir / "0000_0.mp4").exists()
    assert list(out_dir.glob("*.part")) == []


def test_stream_media_with_fsync_guards_and_enospc_cleanup(tmp_path: Path) -> None:
    class _FakeContent:
        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = chunks

        async def iter_chunked(self, _size: int):
            for chunk in self._chunks:
                yield chunk

    def _fake_response(headers: dict[str, str], chunks: list[bytes]) -> Any:
        return SimpleNamespace(headers=headers, content=_FakeContent(chunks))

    out_dir = tmp_path / "media"
    with pytest.raises(ValueError, match="Unsupported Content-Encoding"):
        asyncio.run(
            _stream_media_with_fsync(
                _fake_response({"Content-Encoding": "gzip"}, [b"abc"]),
                out_dir / "0000_0.mp4",
            )
        )
    with pytest.raises(ValueError, match="Truncated media response: expected 10 bytes, got 3"):
        asyncio.run(
            _stream_media_with_fsync(
                _fake_response({"Content-Length": "10"}, [b"abc"]),
                out_dir / "0000_0.mp4",
            )
        )
    assert list(out_dir.glob("*.part")) == []

    part = tmp_path / "enospc.part"
    part.write_bytes(b"partial")

    class _FailingSink:
        def close(self) -> None:
            raise OSError("No space left on device")

    _discard_media_file(_FailingSink(), part)  # type: ignore[arg-type]
    assert not part.exists()


def test_no_test_input_warns_when_skipping_warmup_requests(
    capfd: pytest.CaptureFixture[str],
) -> None:
    async def content_handler(
        request: web.Request, submitted: list[dict[str, Any]]
    ) -> web.StreamResponse:
        return web.json_response({"output_path": "/tmp/v.mp4"}, headers=_timing_headers())

    doc = {
        "backend": "openai-videos",
        "warmup_requests": [{"prompt": "warmup-only"}],
        "requests": [{"prompt": "measured"}],
    }
    workload = load_workload(_args("--workload", json.dumps(doc)))

    async def drive(
        base_url: str, submitted: list[dict[str, Any]]
    ) -> tuple[list[VisualGenRequestRecord], list[dict[str, Any]]]:
        _, _, warmup_records = await _run_video_benchmark(
            base_url,
            workload,
            response_format="path",
            output_format=None,
            no_test_input=True,
        )
        return warmup_records, submitted

    warmup_records, submitted = asyncio.run(_run_with_fake_video_server(content_handler, drive))

    assert warmup_records == []
    assert [p["prompt"] for p in submitted] == ["measured"]
    assert "skips the workload's warmup_requests" in capfd.readouterr().err


def test_fsync_media_persistence_stays_inside_measured_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered = threading.Event()
    release = threading.Event()
    timestamps: dict[str, float] = {}
    real_finish = bvg._finish_media_file

    def gated_finish(sink: Any, temporary: Path, destination: Path) -> None:
        timestamps["enter"] = time.perf_counter()
        entered.set()
        assert release.wait(timeout=5.0)
        real_finish(sink, temporary, destination)
        timestamps["exit"] = time.perf_counter()

    monkeypatch.setattr(bvg, "_finish_media_file", gated_finish)

    async def content_handler(
        request: web.Request, submitted: list[dict[str, Any]]
    ) -> web.StreamResponse:
        body = b"M" * 2048
        headers = {**_timing_headers(), "Content-Length": str(len(body))}
        response = web.StreamResponse(status=200, headers=headers)
        response.content_type = "video/mp4"
        await response.prepare(request)
        await response.write(body)
        await response.write_eof()
        return response

    out_dir = tmp_path / "media"

    async def drive(
        base_url: str, _submitted: list[dict[str, Any]]
    ) -> tuple[list[VisualGenRequestRecord], float]:
        task = asyncio.create_task(
            benchmark(
                backend="openai-videos",
                base_url=base_url,
                model="m",
                workload=_workload(),
                response_format="file",
                output_format="mp4",
                disable_tqdm=True,
                max_concurrency=1,
                no_test_input=True,
                request_timeout=30.0,
                poll_interval=0.001,
                request_rate=float("inf"),
                burstiness=1.0,
                output_media_dir=out_dir,
                fsync_media=True,
            )
        )
        assert await asyncio.to_thread(entered.wait, 5.0)
        assert not task.done()
        release.set()
        return await task

    records, duration = asyncio.run(_run_with_fake_video_server(content_handler, drive))
    finish_elapsed = timestamps["exit"] - timestamps["enter"]

    assert records[0].success
    assert records[0].client_download is not None
    assert records[0].client_e2e is not None
    assert records[0].client_download >= finish_elapsed - 1e-3
    assert records[0].client_e2e >= records[0].client_download
    assert duration >= records[0].client_e2e


def test_fsync_media_cancellation_cleans_temp_file_and_retry_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered = threading.Event()
    release = threading.Event()
    real_open = bvg._open_temp_media
    first_call = True

    def gated_open(destination: Path) -> tuple[Any, Path]:
        nonlocal first_call
        if first_call:
            first_call = False
            entered.set()
            assert release.wait(timeout=5.0)
        return real_open(destination)

    monkeypatch.setattr(bvg, "_open_temp_media", gated_open)

    async def content_handler(
        request: web.Request, submitted: list[dict[str, Any]]
    ) -> web.StreamResponse:
        body = b"R" * 1024
        headers = {**_timing_headers(), "Content-Length": str(len(body))}
        response = web.StreamResponse(status=200, headers=headers)
        response.content_type = "video/mp4"
        await response.prepare(request)
        await response.write(body)
        await response.write_eof()
        return response

    workload = _workload()
    out_dir = tmp_path / "media"

    async def drive(
        base_url: str, _submitted: list[dict[str, Any]]
    ) -> tuple[list[VisualGenRequestRecord], float]:
        def run_once() -> Awaitable[tuple[list[VisualGenRequestRecord], float]]:
            return benchmark(
                backend="openai-videos",
                base_url=base_url,
                model="m",
                workload=workload,
                response_format="file",
                output_format="mp4",
                disable_tqdm=True,
                max_concurrency=1,
                no_test_input=True,
                request_timeout=30.0,
                poll_interval=0.001,
                request_rate=float("inf"),
                burstiness=1.0,
                output_media_dir=out_dir,
                fsync_media=True,
            )

        cancelled_task = asyncio.create_task(run_once())
        assert await asyncio.to_thread(entered.wait, 5.0)
        cancelled_task.cancel()
        await asyncio.sleep(0)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await cancelled_task
        assert list(out_dir.glob("*.part")) == []
        return await run_once()

    records, _ = asyncio.run(_run_with_fake_video_server(content_handler, drive))

    assert records[0].success
    assert (out_dir / "0000_0.mp4").read_bytes() == b"R" * 1024
    assert list(out_dir.glob("*.part")) == []


def _fake_ffprobe_payload(
    *,
    format_name: str = "mov,mp4,m4a,3gp,3g2,mj2",
    codec_name: str = "h264",
    width: int = 1344,
    height: int = 768,
    nb_read_frames: Optional[str] = "124",
    nb_frames: str = "124",
    include_video: bool = True,
    include_audio: bool = True,
    audio_sample_rate: str = "32000",
    audio_channels: int = 2,
    audio_frames: Optional[str] = "162",
    audio_nb_frames: str = "162",
) -> str:
    streams: list[dict[str, Any]] = []
    if include_video:
        video_stream: dict[str, Any] = {
            "codec_type": "video",
            "codec_name": codec_name,
            "width": width,
            "height": height,
            "nb_frames": nb_frames,
            "avg_frame_rate": "24/1",
        }
        if nb_read_frames is not None:
            video_stream["nb_read_frames"] = nb_read_frames
        streams.append(video_stream)
    if include_audio:
        audio_stream: dict[str, Any] = {
            "codec_type": "audio",
            "codec_name": "aac",
            "sample_rate": audio_sample_rate,
            "channels": audio_channels,
            "nb_frames": audio_nb_frames,
        }
        if audio_frames is not None:
            audio_stream["nb_read_frames"] = audio_frames
        streams.append(audio_stream)
    return json.dumps({"format": {"format_name": format_name}, "streams": streams})


_VALID_X264_BYTES = (
    b"\x00\x00\x00\x18ftypmp42"
    b"x264 - core 164 - H.264/MPEG-4 AVC codec - options: cabac=0 ref=1 rc=crf crf=18.0\x00"
)


def _mock_ffprobe(
    monkeypatch: pytest.MonkeyPatch,
    payload: str,
    returncode: int = 0,
    stderr: str = "",
    seen_cmds: Optional[list[list[str]]] = None,
) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if seen_cmds is not None:
            seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, returncode, stdout=payload, stderr=stderr)

    monkeypatch.setattr(bvg.shutil, "which", lambda _name: "/usr/bin/ffprobe")
    monkeypatch.setattr(bvg.subprocess, "run", fake_run)


def test_extract_x264_sei_real_mp4_and_chunk_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_sei = _extract_x264_sei_options(_REAL_X264_MP4)
    assert real_sei is not None
    assert real_sei["rc"] == "crf"
    assert float(real_sei["crf"]) == pytest.approx(23.0)

    monkeypatch.setattr(bvg, "_SEI_CHUNK_BYTES", 128)
    monkeypatch.setattr(bvg, "_SEI_OVERLAP_BYTES", 112)
    split_mp4 = tmp_path / "split.mp4"
    sei = b"x264 - core 164 - options: cabac=0 ref=1 rc=crf crf=18.0\x00"
    # Place the SEI across the 128-byte chunk boundary so chunk 1 stops before crf=18.0\x00.
    split_mp4.write_bytes(b"A" * 100 + sei + b"Z" * 32)
    parsed = _extract_x264_sei_options(split_mp4)
    assert parsed is not None
    assert parsed["rc"] == "crf"
    assert parsed["crf"] == "18.0"


def test_validate_video_artifact_accepts_valid_variants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mp4 = tmp_path / "warmup0000_0.mp4"
    mp4.write_bytes(_VALID_X264_BYTES)
    seen_cmds: list[list[str]] = []

    _mock_ffprobe(monkeypatch, _fake_ffprobe_payload(include_audio=False), seen_cmds=seen_cmds)
    _validate_video_artifact(
        mp4,
        label="warmup_requests[0]",
        output_format="mp4",
        encoder_params={"x264_preset": "ultrafast", "x264_crf": 18},
    )
    assert seen_cmds[-1][0] == "/usr/bin/ffprobe"
    assert "-count_frames" in seen_cmds[-1]

    # Rounded dimensions/frames/fps do not false-fail; audio present is checked when present.
    _mock_ffprobe(
        monkeypatch,
        _fake_ffprobe_payload(width=832, height=480, nb_read_frames="77", include_audio=True),
    )
    _validate_video_artifact(
        mp4,
        label="warmup_requests[0]",
        output_format="mp4",
        encoder_params={"x264_preset": "ultrafast", "x264_crf": 18},
    )

    lossless = tmp_path / "lossless.mp4"
    lossless.write_bytes(b"ftypmp42 x264 - core 164 - options: cabac=0 rc=cqp qp=0\x00")
    _validate_video_artifact(
        lossless,
        label="warmup_requests[0]",
        output_format="mp4",
        encoder_params={"x264_preset": "ultrafast", "x264_crf": 0},
    )


@pytest.mark.parametrize(
    "raw_bytes, probe_kwargs, returncode, match",
    [
        (_VALID_X264_BYTES, {"format_name": "avi"}, 0, "expected mp4 container"),
        (_VALID_X264_BYTES, {"include_video": False}, 0, "no video stream"),
        (
            _VALID_X264_BYTES,
            {"nb_read_frames": None, "nb_frames": "124"},
            0,
            "video stream has no decodable frames.*h264",
        ),
        (_VALID_X264_BYTES, {"codec_name": "mjpeg"}, 0, "expected h264 video codec"),
        (b"no-sei-bytes", {}, 0, "missing libx264 SEI metadata"),
        (
            b"ftypmp42 x264 - core 164 - options: rc=crf crf=23.0\x00",
            {},
            0,
            "!= expected crf 18",
        ),
        (
            _VALID_X264_BYTES,
            {"audio_frames": None, "audio_nb_frames": "162"},
            0,
            "audio stream has no decodable frames.*aac",
        ),
        (_VALID_X264_BYTES, {}, 1, "ffprobe failed"),
    ],
    ids=[
        "wrong-container",
        "no-video-stream",
        "missing-video-nb-read-frames",
        "wrong-codec",
        "missing-sei",
        "wrong-crf",
        "missing-audio-nb-read-frames",
        "ffprobe-nonzero",
    ],
)
def test_validate_video_artifact_rejects_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw_bytes: bytes,
    probe_kwargs: dict[str, Any],
    returncode: int,
    match: str,
) -> None:
    mp4 = tmp_path / "warmup0000_0.mp4"
    mp4.write_bytes(raw_bytes)
    _mock_ffprobe(
        monkeypatch,
        _fake_ffprobe_payload(**probe_kwargs),
        returncode=returncode,
        stderr="corrupt moov atom" if returncode else "",
    )
    with pytest.raises(ValueError, match=match):
        _validate_video_artifact(
            mp4,
            label="warmup_requests[0]",
            output_format="mp4",
            encoder_params={"x264_preset": "ultrafast", "x264_crf": 18},
        )


def test_validate_video_artifact_timeout_and_temp_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mp4 = tmp_path / "probe_0.mp4"
    mp4.write_bytes(_VALID_X264_BYTES)
    seen_timeouts: list[float] = []

    def raise_timeout(cmd: list[str], **kwargs: Any) -> Any:
        seen_timeouts.append(kwargs["timeout"])
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs["timeout"])

    monkeypatch.setattr(bvg.shutil, "which", lambda _name: "/usr/bin/ffprobe")
    monkeypatch.setattr(bvg.subprocess, "run", raise_timeout)
    with pytest.raises(ValueError, match=r"requests\[0\]: ffprobe timed out.*--output-media-dir"):
        _validate_video_artifact(
            mp4,
            label="requests[0]",
            output_format="mp4",
            is_temporary=True,
        )
    assert seen_timeouts == [bvg._WARMUP_FFPROBE_TIMEOUT_S]


def test_pre_benchmark_auto_validation_and_skip_conditions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warmup_doc = {
        "backend": "openai-videos",
        "common_params": {"width": 1344, "height": 768, "num_frames": 124, "frame_rate": 24.0},
        "warmup_requests": [{"prompt": "warmup-0", "seed": 11}],
        "requests": [{"prompt": "measured-0", "seed": 23}, {"prompt": "measured-1", "seed": 29}],
    }
    warmup_workload = load_workload(_args("--workload", json.dumps(warmup_doc)))
    probe_workload = _workload()

    async def content_handler(
        request: web.Request, submitted: list[dict[str, Any]]
    ) -> web.StreamResponse:
        body = _VALID_X264_BYTES
        headers = {**_timing_headers(), "Content-Length": str(len(body))}
        response = web.StreamResponse(status=200, headers=headers)
        response.content_type = "video/mp4"
        await response.prepare(request)
        await response.write(body)
        await response.write_eof()
        return response

    monkeypatch.setattr(bvg.shutil, "which", lambda _name: "/usr/bin/ffprobe")
    _mock_ffprobe(monkeypatch, _fake_ffprobe_payload(nb_read_frames=None, nb_frames="124"))

    async def drive_fail_warmup(
        base_url: str, submitted: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        with pytest.raises(ValueError, match=r"warmup_requests\[0\].*no decodable frames"):
            await _run_video_benchmark(
                base_url,
                warmup_workload,
                no_test_input=False,
                output_media_dir=tmp_path / "fail_media",
                encoder_params={"x264_preset": "ultrafast", "x264_crf": 18},
                fsync_media=True,
            )
        return submitted

    submitted_fail = asyncio.run(_run_with_fake_video_server(content_handler, drive_fail_warmup))
    assert [p["prompt"] for p in submitted_fail] == ["warmup-0"]

    async def drive_fail_probe(
        base_url: str, submitted: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        with pytest.raises(ValueError, match=r"requests\[0\].*--output-media-dir"):
            await _run_video_benchmark(
                base_url,
                probe_workload,
                no_test_input=False,
                output_media_dir=None,
                encoder_params={"x264_preset": "ultrafast", "x264_crf": 18},
            )
        return submitted

    submitted_probe_fail = asyncio.run(
        _run_with_fake_video_server(content_handler, drive_fail_probe)
    )
    assert [p["prompt"] for p in submitted_probe_fail] == ["p"]

    seen_cmds: list[list[str]] = []
    _mock_ffprobe(monkeypatch, _fake_ffprobe_payload(), seen_cmds=seen_cmds)

    async def drive_tensor_skip(base_url: str, _submitted: list[dict[str, Any]]) -> None:
        await run_pre_benchmark(
            backend="openai-videos",
            base_url=base_url,
            model="test-model",
            workload=probe_workload,
            response_format="file",
            output_format="safetensors",
            no_test_input=False,
            request_timeout=30.0,
            poll_interval=0.001,
            output_media_dir=None,
        )

    asyncio.run(_run_with_fake_video_server(content_handler, drive_tensor_skip))
    assert seen_cmds == []

    async def tensor_content_handler(
        request: web.Request, submitted: list[dict[str, Any]]
    ) -> web.StreamResponse:
        body = b"not-an-mp4"
        headers = {
            **_timing_headers(),
            "Content-Length": str(len(body)),
            "Content-Disposition": 'attachment; filename="vid-0.safetensors"',
        }
        response = web.StreamResponse(status=200, headers=headers)
        response.content_type = "application/octet-stream"
        await response.prepare(request)
        await response.write(body)
        await response.write_eof()
        return response

    _mock_ffprobe(monkeypatch, "", returncode=1, stderr="Invalid data found")

    async def drive_x264_rejects_tensor_response(
        base_url: str, _submitted: list[dict[str, Any]]
    ) -> None:
        with pytest.raises(ValueError, match=r"requests\[0\]: ffprobe failed"):
            await run_pre_benchmark(
                backend="openai-videos",
                base_url=base_url,
                model="test-model",
                workload=probe_workload,
                response_format="file",
                output_format=None,
                no_test_input=False,
                request_timeout=30.0,
                poll_interval=0.001,
                output_media_dir=None,
                encoder_params={"x264_preset": "ultrafast"},
            )

    asyncio.run(
        _run_with_fake_video_server(tensor_content_handler, drive_x264_rejects_tensor_response)
    )
    _mock_ffprobe(monkeypatch, _fake_ffprobe_payload())

    async def drive_pass(
        base_url: str, submitted: list[dict[str, Any]]
    ) -> tuple[list[VisualGenRequestRecord], list[VisualGenRequestRecord], list[dict[str, Any]]]:
        records, _, warmup_records = await _run_video_benchmark(
            base_url,
            warmup_workload,
            no_test_input=False,
            output_media_dir=None,
            encoder_params={"x264_preset": "ultrafast", "x264_crf": 18},
        )
        return records, warmup_records, submitted

    records, warmup_records, submitted_pass = asyncio.run(
        _run_with_fake_video_server(content_handler, drive_pass)
    )
    assert len(warmup_records) == 1 and warmup_records[0].success
    assert len(records) == 2 and all(r.success for r in records)
    assert [p["prompt"] for p in submitted_pass] == ["warmup-0", "measured-0", "measured-1"]


def test_main_wires_warmup_fsync_and_result_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bvg.shutil, "which", lambda _name: None)

    async def content_handler(
        request: web.Request, submitted: list[dict[str, Any]]
    ) -> web.StreamResponse:
        body = _VALID_X264_BYTES
        headers = {**_timing_headers(), "Content-Length": str(len(body))}
        response = web.StreamResponse(status=200, headers=headers)
        response.content_type = "video/mp4"
        await response.prepare(request)
        await response.write(body)
        await response.write_eof()
        return response

    doc_path = tmp_path / "workload.json"
    doc_path.write_text(
        json.dumps(
            {
                "backend": "openai-videos",
                "warmup_requests": [{"prompt": "warmup-main"}],
                "requests": [{"prompt": "measured-main"}],
            }
        )
    )
    out_dir = tmp_path / "media"
    result_dir = tmp_path / "results"

    async def run_cli() -> dict[str, Any]:
        app, submitted = _start_fake_video_server(content_handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        try:
            port = runner.addresses[0][1]
            argv = [
                "--workload",
                str(doc_path),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--poll-interval",
                "0.001",
                "--response-format",
                "file",
                "--format",
                "mp4",
                "--x264-preset",
                "ultrafast",
                "--x264-crf",
                "18",
                "--fsync-media",
                "--output-media-dir",
                str(out_dir),
                "--disable-tqdm",
                "--save-result",
                "--save-detailed",
                "--result-dir",
                str(result_dir),
                "--result-filename",
                "result.json",
            ]
            gc_was_enabled = gc.isenabled()
            try:
                await asyncio.to_thread(bvg.main, _args(*argv))
            finally:
                if gc_was_enabled:
                    gc.enable()
            assert [p["prompt"] for p in submitted] == ["warmup-main", "measured-main"]
            return json.loads((result_dir / "result.json").read_text())
        finally:
            await runner.cleanup()

    result = asyncio.run(run_cli())
    assert result["completed"] == 1
    assert result["config"]["fsync_media"] is True
    assert result["config"]["x264_preset"] == "ultrafast"
    assert result["config"]["x264_crf"] == 18
    assert len(result["warmup"]) == 1
    assert result["warmup"][0]["prompt"] == "warmup-main"
    assert (out_dir / "warmup0000_0.mp4").read_bytes() == _VALID_X264_BYTES
    assert (out_dir / "0000_0.mp4").read_bytes() == _VALID_X264_BYTES
    assert result["timings"]["client_download"] is not None

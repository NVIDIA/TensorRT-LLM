# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for aggregated usage chunks in streaming /v1/completions."""

import json

import pytest
from test_common.serve.app_factory import AggConfig, isolated_serve_env
from test_common.serve.fakes import FakeLLM, ScriptedOutput, ScriptedStep

pytestmark = pytest.mark.cpu_only


def _parse_sse_chunks(body: str) -> list[dict | str]:
    chunks: list[dict | str] = []
    for raw_frame in body.split("\n\n"):
        line = raw_frame.strip()
        if not line.startswith("data: "):
            continue
        payload = line[6:].strip()
        if payload == "[DONE]":
            chunks.append("[DONE]")
        else:
            chunks.append(json.loads(payload))
    return chunks


def test_multi_prompt_stream_emits_single_aggregated_usage_chunk_at_end(tmp_path) -> None:
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig(num_postprocess_workers=1))
        prompt_a_steps = (
            ScriptedStep(text="ok", token_ids=(7,)),
            ScriptedStep(text=" hi", token_ids=(5,), finish_reason="stop"),
        )
        prompt_b_steps = (
            ScriptedStep(text="hello", token_ids=(6,)),
            ScriptedStep(text=" world", token_ids=(8,)),
            ScriptedStep(text=" ok", token_ids=(7,)),
            ScriptedStep(text=" hi", token_ids=(5,), finish_reason="stop"),
        )
        # Script first for streaming, then identical outputs for non-streaming parity.
        assert isinstance(server.generator, FakeLLM)
        server.generator.script(
            ScriptedOutput(steps=prompt_a_steps, prompt_token_ids=(1, 2, 3), cached_tokens=2),
            ScriptedOutput(steps=prompt_b_steps, prompt_token_ids=(1, 2, 3, 4, 5), cached_tokens=3),
            ScriptedOutput(steps=prompt_a_steps, prompt_token_ids=(1, 2, 3), cached_tokens=2),
            ScriptedOutput(steps=prompt_b_steps, prompt_token_ids=(1, 2, 3, 4, 5), cached_tokens=3),
        )
        client = env.client(server.app)

        stream_resp = client.post(
            "/v1/completions",
            json={
                "model": "fake-model",
                "prompt": ["hi hello ok", "hi hello ok world hi"],
                "max_tokens": 8,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        assert stream_resp.status_code == 200, stream_resp.text
        chunks = _parse_sse_chunks(stream_resp.text)
        assert chunks[-1] == "[DONE]"
        json_chunks = [c for c in chunks[:-1] if isinstance(c, dict)]

        usage_chunks = [c for c in json_chunks if c.get("choices") == []]
        choice_chunks = [c for c in json_chunks if c.get("choices")]
        assert len(usage_chunks) == 1
        assert json_chunks[-1] is usage_chunks[0]

        text_by_index = {0: "", 1: ""}
        for chunk in choice_chunks:
            for choice in chunk["choices"]:
                text_by_index[choice["index"]] += choice["text"]
        assert text_by_index == {0: "ok hi", 1: "hello world ok hi"}

        # Every choice chunk and the final usage chunk share the same stream metadata.
        assert len({c["id"] for c in json_chunks}) == 1
        assert len({c["created"] for c in json_chunks}) == 1

        usage = usage_chunks[0]["usage"]
        assert usage["prompt_tokens"] == 8
        assert usage["completion_tokens"] == 6
        assert usage["total_tokens"] == 14
        assert usage["prompt_tokens_details"]["cached_tokens"] == 5

        non_stream_resp = client.post(
            "/v1/completions",
            json={
                "model": "fake-model",
                "prompt": ["hi hello ok", "hi hello ok world hi"],
                "max_tokens": 8,
                "stream": False,
            },
        )
        assert non_stream_resp.status_code == 200, non_stream_resp.text
        non_stream_usage = non_stream_resp.json()["usage"]
        assert usage["prompt_tokens"] == non_stream_usage["prompt_tokens"]
        assert usage["completion_tokens"] == non_stream_usage["completion_tokens"]
        assert usage["total_tokens"] == non_stream_usage["total_tokens"]
        assert (
            usage["prompt_tokens_details"]["cached_tokens"]
            == non_stream_usage["prompt_tokens_details"]["cached_tokens"]
        )


def test_multi_prompt_stream_keeps_continuous_usage_and_aggregates_final_usage(tmp_path) -> None:
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig(num_postprocess_workers=1))
        assert isinstance(server.generator, FakeLLM)
        server.generator.script(
            ScriptedOutput(
                steps=(ScriptedStep(text="ok", token_ids=(7,), finish_reason="stop"),),
                prompt_token_ids=(1, 2, 3),
            ),
            ScriptedOutput(
                steps=(
                    ScriptedStep(text="hello", token_ids=(6,)),
                    ScriptedStep(text=" world", token_ids=(8,), finish_reason="stop"),
                ),
                prompt_token_ids=(1, 2, 3, 4),
            ),
        )
        client = env.client(server.app)

        resp = client.post(
            "/v1/completions",
            json={
                "model": "fake-model",
                "prompt": ["hi", "hello"],
                "max_tokens": 8,
                "stream": True,
                "stream_options": {"include_usage": True, "continuous_usage_stats": True},
            },
        )
        assert resp.status_code == 200, resp.text
        chunks = _parse_sse_chunks(resp.text)
        assert chunks[-1] == "[DONE]"
        json_chunks = [c for c in chunks[:-1] if isinstance(c, dict)]

        choice_chunks = [c for c in json_chunks if c.get("choices")]
        usage_chunks = [c for c in json_chunks if c.get("choices") == []]
        assert len(choice_chunks) == 3
        usage_by_choice_index: dict[int, list[tuple[int, int, int]]] = {}
        for chunk in choice_chunks:
            chunk_usage = chunk.get("usage")
            assert isinstance(chunk_usage, dict)
            triple = (
                chunk_usage["prompt_tokens"],
                chunk_usage["completion_tokens"],
                chunk_usage["total_tokens"],
            )
            assert len(chunk["choices"]) == 1
            idx = chunk["choices"][0]["index"]
            usage_by_choice_index.setdefault(idx, []).append(triple)
        assert usage_by_choice_index == {
            0: [(3, 1, 4)],
            1: [(4, 1, 5), (4, 2, 6)],
        }
        assert len(usage_chunks) == 1
        assert json_chunks[-1] is usage_chunks[0]
        assert usage_chunks[0]["usage"]["prompt_tokens"] == 7
        assert usage_chunks[0]["usage"]["completion_tokens"] == 3
        assert usage_chunks[0]["usage"]["total_tokens"] == 10


def test_multi_prompt_stream_with_n_gt_1_aggregates_all_choices_usage(tmp_path) -> None:
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig(num_postprocess_workers=1))
        assert isinstance(server.generator, FakeLLM)
        server.generator.script(
            ScriptedOutput(
                steps=(
                    ScriptedStep(text="ok", token_ids=(7,), finish_reason="stop", index=0),
                    ScriptedStep(text="hi", token_ids=(5,), index=1),
                    ScriptedStep(text=" ok", token_ids=(7,), finish_reason="stop", index=1),
                ),
                prompt_token_ids=(1, 2),
            ),
            ScriptedOutput(
                steps=(
                    ScriptedStep(text="hello", token_ids=(6,), finish_reason="stop", index=0),
                    ScriptedStep(text="world", token_ids=(8,), finish_reason="stop", index=1),
                ),
                prompt_token_ids=(1, 2, 3),
            ),
        )
        client = env.client(server.app)

        resp = client.post(
            "/v1/completions",
            json={
                "model": "fake-model",
                "prompt": ["hi", "hello"],
                "n": 2,
                "max_tokens": 8,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        assert resp.status_code == 200, resp.text
        chunks = _parse_sse_chunks(resp.text)
        json_chunks = [c for c in chunks[:-1] if isinstance(c, dict)]
        usage_chunks = [c for c in json_chunks if c.get("choices") == []]
        assert len(usage_chunks) == 1
        assert usage_chunks[0]["usage"]["prompt_tokens"] == 5
        assert usage_chunks[0]["usage"]["completion_tokens"] == 5
        assert usage_chunks[0]["usage"]["total_tokens"] == 10


def test_single_prompt_and_no_include_usage_behavior_unchanged(tmp_path) -> None:
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig(num_postprocess_workers=1))
        assert isinstance(server.generator, FakeLLM)
        server.generator.script(
            ScriptedOutput(
                steps=(ScriptedStep(text="ok", token_ids=(7,), finish_reason="stop"),),
                prompt_token_ids=(1, 2, 3),
            ),
            ScriptedOutput(
                steps=(ScriptedStep(text="ok", token_ids=(7,), finish_reason="stop"),),
                prompt_token_ids=(1, 2),
            ),
            ScriptedOutput(
                steps=(ScriptedStep(text="hi", token_ids=(5,), finish_reason="stop"),),
                prompt_token_ids=(1, 2, 3),
            ),
        )
        client = env.client(server.app)

        single = client.post(
            "/v1/completions",
            json={
                "model": "fake-model",
                "prompt": "hi",
                "max_tokens": 4,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        assert single.status_code == 200
        single_chunks = [c for c in _parse_sse_chunks(single.text) if isinstance(c, dict)]
        single_usage = [c for c in single_chunks if c.get("choices") == []]
        assert len(single_usage) == 1
        assert single_usage[0]["usage"]["prompt_tokens"] == 3
        assert single_usage[0]["usage"]["completion_tokens"] == 1

        no_usage = client.post(
            "/v1/completions",
            json={
                "model": "fake-model",
                "prompt": ["hi", "hello"],
                "max_tokens": 4,
                "stream": True,
            },
        )
        assert no_usage.status_code == 200
        no_usage_chunks = [c for c in _parse_sse_chunks(no_usage.text) if isinstance(c, dict)]
        assert len([c for c in no_usage_chunks if c.get("choices")]) == 2
        assert [c for c in no_usage_chunks if c.get("choices") == []] == []


def test_multi_prompt_stream_error_skips_partial_aggregated_usage(tmp_path) -> None:
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig(num_postprocess_workers=1))
        assert isinstance(server.generator, FakeLLM)
        server.generator.script(
            ScriptedOutput(
                steps=(ScriptedStep(text="ok", token_ids=(7,), finish_reason="stop"),),
                prompt_token_ids=(1, 2, 3),
            ),
            ScriptedOutput(
                steps=(),
                raise_after_steps=RuntimeError("boom"),
                prompt_token_ids=(1, 2, 3, 4),
            ),
        )
        client = env.client(server.app)

        resp = client.post(
            "/v1/completions",
            json={
                "model": "fake-model",
                "prompt": ["hi", "hello"],
                "max_tokens": 4,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        assert resp.status_code == 200
        chunks = _parse_sse_chunks(resp.text)
        json_chunks = [c for c in chunks if isinstance(c, dict)]
        assert any("error" in c for c in json_chunks)
        assert [c for c in json_chunks if c.get("choices") == []] == []

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from tensorrt_llm.bench.benchmark import low_latency
from tensorrt_llm.bench.dataclasses.general import InferenceRequest

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("turns", [["first turn", "second turn"], None])
def test_latency_passes_tokenizer_for_multi_turn_requests(monkeypatch, tmp_path, turns):
    dataset = tmp_path / "dataset.jsonl"
    dataset.touch()
    options = SimpleNamespace(
        backend="pytorch",
        beam_width=1,
        checkpoint_format=None,
        checkpoint_path=tmp_path,
        concurrency=1,
        dataset_path=dataset,
        duration=None,
        iteration_log=None,
        iteration_writer=SimpleNamespace(capture=nullcontext, full_address=None),
        kv_cache_percent=0.5,
        max_input_len=128,
        max_seq_len=128,
        modality=None,
        model="test-model",
        model_type="decoder",
        num_requests=1,
        output_json=None,
        report_json=None,
        request_json=None,
        warmup=1,
    )
    bench_env = SimpleNamespace(
        checkpoint_path=tmp_path, model=options.model, revision=None, telemetry_config=None
    )
    request = InferenceRequest(task_id=0, input_ids=[1, 2], output_tokens=8, turns=turns)
    requests = [request]
    tokenizer = MagicMock()
    metadata = MagicMock()
    runtime_config = MagicMock()
    runtime_config.get_llm_args.return_value = {}
    runtime_config.decoding_config.decoding_mode = low_latency.SpeculativeDecodingMode.NONE
    llm = MagicMock()
    benchmark = AsyncMock()
    calls = {
        "get_general_cli_options": lambda *_: options,
        "initialize_tokenizer": lambda *_: tokenizer,
        "create_dataset_from_stream": lambda *_, **__: (metadata, requests),
        "get_settings": lambda *_: {"settings_config": {"max_num_tokens": 128}},
        "collect_explicit_cli_keys": set,
        "RuntimeConfig": lambda **_: runtime_config,
        "get_llm": lambda *_: llm,
        "generate_warmup_dataset": lambda *_: requests,
        "async_benchmark": benchmark,
        "SamplingParams": MagicMock(),
        "ReportUtility": MagicMock(),
        "generate_json_report": MagicMock(),
    }
    for name, stub in calls.items():
        monkeypatch.setattr(low_latency, name, stub)

    low_latency.latency_command.callback.__wrapped__(bench_env, sampler_options=None)

    expected = tokenizer if turns else None
    assert benchmark.await_count == 2
    for args, kwargs in benchmark.await_args_list:
        assert args[3] == requests
        assert kwargs.get("tokenizer") is expected

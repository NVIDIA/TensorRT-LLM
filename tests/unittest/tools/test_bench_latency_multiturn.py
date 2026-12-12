# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import click
import pytest

from tensorrt_llm.bench.benchmark import low_latency
from tensorrt_llm.bench.benchmark.utils.asynchronous import LlmManager
from tensorrt_llm.bench.dataclasses.general import InferenceRequest
from tensorrt_llm.bench.dataclasses.reporting import ReportUtility
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.llmapi.llm import LLM
from tensorrt_llm.llmapi.llm_args import BaseLlmArgs

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "turns, modality, cli_limit, yaml_capacity, expected_capacity, beam_width, sampler_options",
    [
        (["q1", "q2"], None, None, {}, {"max_num_tokens": 9012}, 1, {}),
        (["q1", "q2"], None, None, {}, {"max_num_tokens": 9020}, 2, {}),
        (["q1", "q2"], None, None, {}, {"max_num_tokens": 9020}, 1, {"n": 2, "temperature": 0.6}),
        (["q1", "q2"], None, 256, {}, {"max_seq_len": 256, "max_num_tokens": 128}, 1, {}),
        (
            ["q1", "q2"],
            None,
            None,
            {"max_seq_len": 256, "max_num_tokens": 240},
            {"max_seq_len": 256, "max_num_tokens": 240},
            1,
            {},
        ),
        (
            ["q1", "q2"],
            None,
            512,
            {"max_seq_len": 256, "max_num_tokens": 240},
            {"max_seq_len": 512, "max_num_tokens": 240},
            1,
            {},
        ),
        (None, None, None, {}, {"max_seq_len": 128, "max_num_tokens": 128}, 1, {}),
        (["q1", "q2"], "image", None, {}, None, 1, {}),
    ],
)
def test_latency_preserves_multi_turn_worker_inputs(
    monkeypatch,
    tmp_path,
    turns,
    modality,
    cli_limit,
    yaml_capacity,
    expected_capacity,
    beam_width,
    sampler_options,
):
    dataset = tmp_path / "dataset.jsonl"
    dataset.touch()
    options = SimpleNamespace(
        backend="pytorch",
        beam_width=beam_width,
        checkpoint_format=None,
        checkpoint_path=tmp_path,
        concurrency=1,
        dataset_path=dataset,
        duration=None,
        iteration_log=None,
        iteration_writer=SimpleNamespace(capture=nullcontext, full_address=None),
        kv_cache_percent=0.5,
        max_input_len=128,
        max_seq_len=cli_limit,
        modality=modality,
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
    use_long_prompt = bool(turns) and cli_limit is None and not yaml_capacity
    rendered_base_len = 9000 if use_long_prompt else 32
    tokenizer.apply_chat_template.side_effect = lambda messages, **_: (
        [1]
        * (
            rendered_base_len
            + len(messages)
            + sum(len(message["content"]) for message in messages if message["role"] == "assistant")
        )
    )
    tokenizer.decode.side_effect = lambda ids, **_: "x" * len(ids)
    metadata = MagicMock(max_sequence_length=128)
    runtime_config = MagicMock()
    runtime_config.settings_config.max_num_tokens = 128
    runtime_config.get_llm_args.side_effect = lambda *, infer_max_num_tokens=False: {
        "max_num_tokens": None if infer_max_num_tokens else 128,
        **yaml_capacity,
    }

    runtime_config.decoding_config.decoding_mode = low_latency.SpeculativeDecodingMode.NONE
    llm = MagicMock()
    get_llm = MagicMock(return_value=llm)
    benchmark = AsyncMock()
    calls = {
        "get_general_cli_options": lambda *_: options,
        "initialize_tokenizer": lambda *_: tokenizer,
        "create_dataset_from_stream": lambda *_, **__: (metadata, requests),
        "get_settings": lambda *_: {"settings_config": {"max_num_tokens": 128}},
        "collect_explicit_cli_keys": set,
        "RuntimeConfig": lambda **_: runtime_config,
        "get_llm": get_llm,
        "generate_warmup_dataset": lambda *_: requests,
        "async_benchmark": benchmark,
        "update_metadata_for_multimodal": lambda metadata, _: metadata,
        "ReportUtility": MagicMock(),
        "generate_json_report": MagicMock(),
    }
    for name, stub in calls.items():
        monkeypatch.setattr(low_latency, name, stub)

    if modality is not None:
        with pytest.raises(click.UsageError, match="supports text conversations only"):
            low_latency.latency_command.callback.__wrapped__(bench_env, sampler_options=None)
        get_llm.assert_not_called()
        return

    sampler_path = None
    if sampler_options:
        sampler_path = tmp_path / "sampler.yml"
        sampler_path.write_text("".join(f"{k}: {v}\n" for k, v in sampler_options.items()))
    low_latency.latency_command.callback.__wrapped__(bench_env, sampler_options=sampler_path)

    engine_args = get_llm.call_args.args[1]
    if use_long_prompt:
        args = BaseLlmArgs.model_construct(max_num_tokens=engine_args["max_num_tokens"])
        args.normalize_optional_fields_to_defaults()
        frontend = SimpleNamespace(
            args=SimpleNamespace(
                enable_chunked_prefill=False,
                max_num_tokens=args.max_num_tokens,
                parallel_config=SimpleNamespace(cp_size=1),
            ),
            _check_one_model_speculative_sampling=lambda _: None,
        )
        expected_sequences = sampler_options.get("n", beam_width)
        sampling_params = benchmark.await_args.args[1]
        assert sampling_params.n == expected_sequences

        def generate_async(input_ids, **kwargs):
            LLM._check_arguments(
                frontend, len(input_ids), kwargs["sampling_params"], is_gen_only=False
            )
            result = SimpleNamespace(
                id=0,
                decoding_iter=0,
                finished=True,
                outputs=[
                    SimpleNamespace(token_ids=[1] * request.output_tokens)
                    for _ in range(expected_sequences)
                ],
            )
            return SimpleNamespace(aresult=AsyncMock(return_value=result))

        llm.generate_async.side_effect = generate_async

        async def run_conversation():
            outbox = asyncio.Queue()
            manager = LlmManager(llm, outbox, streaming=False, tokenizer=tokenizer)
            await manager.process_request(request, sampling_params, None)
            assert outbox.get_nowait().response_is_final

        asyncio.run(run_conversation())
        prompt_lengths = [len(call.args[0]) for call in llm.generate_async.call_args_list]
        assert prompt_lengths == [9001, 9003 + expected_sequences * request.output_tokens]
    assert {
        key: engine_args[key] for key in ("max_seq_len", "max_num_tokens") if key in engine_args
    } == expected_capacity
    expected = tokenizer if turns else None
    assert benchmark.await_count == 2
    for args, kwargs in benchmark.await_args_list:
        assert args[3] == requests
        assert kwargs.get("tokenizer") is expected


@pytest.mark.parametrize("requested_capacity", [None, 10000])
def test_report_prefers_resolved_engine_capacity(monkeypatch, requested_capacity):
    worker = SimpleNamespace(
        engine=SimpleNamespace(
            model_engine=SimpleNamespace(
                max_num_tokens=9216,
                model=SimpleNamespace(model_config=SimpleNamespace(torch_dtype=None)),
            )
        )
    )
    report = ReportUtility.__new__(ReportUtility)
    report.engine_config = BaseWorker.get_engine_config(worker)
    report.kwargs = {"max_num_tokens": requested_capacity, "kv_cache_config": {}}
    report.rt_cfg = SimpleNamespace(
        model="test-model",
        model_path=None,
        revision=None,
        sw_version="test",
        mapping={"tp_size": 1, "pp_size": 1, "moe_ep_size": 1, "world_size": 1},
        settings_config=SimpleNamespace(
            max_batch_size=1, max_num_tokens=128, scheduler_policy=None
        ),
        decoding_config=None,
    )
    report.startup_metrics = None
    report.dataset_metadata = MagicMock()
    report.statistics = MagicMock(total_energy=None, batch_full_output_throughput_tok_ns=None)
    report.statistics.request_latency_percentiles.model_dump.return_value = {}
    report.streaming = False
    monkeypatch.setattr(ReportUtility, "_query_gpu_info", lambda _: None)

    assert report.get_statistics_dict()["world_info"]["max_num_tokens"] == 9216

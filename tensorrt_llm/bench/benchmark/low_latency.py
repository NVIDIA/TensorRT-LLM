# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
from __future__ import annotations

import asyncio
from functools import partial
from pathlib import Path

import click
from click_option_group import (MutuallyExclusiveOptionGroup, OptionGroup,
                                optgroup)
from huggingface_hub import snapshot_download

from tensorrt_llm.bench.benchmark import (collect_explicit_cli_keys,
                                          generate_json_report,
                                          get_general_cli_options, get_llm)
from tensorrt_llm.bench.benchmark.utils.asynchronous import async_benchmark
from tensorrt_llm.bench.benchmark.utils.general import generate_warmup_dataset
from tensorrt_llm.bench.dataclasses.configuration import RuntimeConfig
from tensorrt_llm.bench.dataclasses.general import (BenchmarkEnvironment,
                                                    InferenceRequest)
from tensorrt_llm.bench.dataclasses.reporting import ReportUtility
from tensorrt_llm.commands._telemetry import TelemetryCommand
from tensorrt_llm.llmapi import CapacitySchedulerPolicy
from tensorrt_llm.models.modeling_utils import SpeculativeDecodingMode

# isort: off
from tensorrt_llm.bench.benchmark.utils.general import (
    get_settings, update_sampler_args_with_extra_options,
    ALL_SUPPORTED_BACKENDS)
# isort: on
from tensorrt_llm.bench.utils.data import (DatasetFormatError,
                                           create_dataset_from_stream,
                                           initialize_tokenizer,
                                           update_metadata_for_multimodal)
from tensorrt_llm.logger import logger
from tensorrt_llm.sampling_params import SamplingParams


def _multi_turn_token_budget(requests: list[InferenceRequest], tokenizer,
                             num_return_sequences: int) -> int:
    """Estimate the largest rendered prefill plus one token.

    Assistant turns are not available before generation. Render the known
    prefixes and reserve the output budget of every sequence retained from
    prior turns.
    """
    max_prompt_len = 0
    for request in requests:
        if not request.is_multi_turn:
            max_prompt_len = max(max_prompt_len, len(request.input_ids or []))
            continue
        messages = []
        for turn, question in enumerate(request.turns):
            messages.append({"role": "user", "content": question})
            input_ids = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_dict=False)
            history_tokens = turn * request.output_tokens * num_return_sequences
            estimated_len = len(input_ids) + history_tokens
            max_prompt_len = max(max_prompt_len, estimated_len)
            messages.append({"role": "assistant", "content": ""})
    return max_prompt_len + 1


@click.command(name="latency", cls=TelemetryCommand, telemetry_llm_startup=True)
@optgroup.group("Engine run configuration",
                help="Runtime settings for executing a TensorRT LLM model.")
@optgroup.option(
    "--config",
    "--extra_llm_api_options",
    "extra_llm_api_options",
    type=str,
    default=None,
    help="Path to a YAML configuration file. Explicit CLI flags take precedence "
    "over values in this file. Can be specified as either --config or "
    "--extra_llm_api_options. For multi-turn datasets, set max_num_tokens "
    "in this file to override the estimated prefill token budget.")
@optgroup.option(
    "--backend",
    type=click.Choice(ALL_SUPPORTED_BACKENDS),
    default="pytorch",
    help="The backend to use for benchmark. Default is pytorch backend.")
@optgroup.option(
    "--kv_cache_free_gpu_mem_fraction",
    type=float,
    default=.90,
    help="The percentage of memory to use for KV Cache after model load.",
)
@optgroup.option(
    "--max_seq_len",
    type=int,
    default=None,
    help="Maximum sequence length. Multi-turn benchmarks default to the "
    "model's context limit, which can require larger runtime buffers.",
)
@optgroup.group(
    "Engine Input Configuration",
    help="Input configuration for driving the engine.",
)
@optgroup.option(
    "--dataset",
    type=click.Path(exists=True,
                    readable=True,
                    path_type=Path,
                    resolve_path=True),
    default=None,
    help="Pass in a dataset file for parsing instead of stdin.",
)
@optgroup.option(
    "--modality",
    type=click.Choice(["image", "video"]),
    default=None,
    help="Modality of the multimodal requests.",
)
@optgroup.option(
    "--max_input_len",
    type=int,
    default=4096,
    help=
    "Maximum input sequence length to use for multimodal models. This is used only when --modality "
    "is specified since the actual number of vision tokens is unknown before the model is run.",
)
@optgroup.option(
    "--custom_tokenizer",
    type=str,
    default=None,
    help="Custom tokenizer alias (e.g., 'deepseek_v32') or "
    "fully-qualified 'module.path.ClassName' for models whose HF tokenizer "
    "is incompatible with AutoTokenizer.",
)
@optgroup.option(
    "--num_requests",
    type=int,
    default=0,
    help="Number of requests to cap benchmark run at. Minimum between value and"
    "length of dataset.",
)
@optgroup.option(
    "--duration",
    type=click.IntRange(min=1),
    default=None,
    help=
    "Maximum run time in seconds. Benchmark stops at whichever limit is hit first (num_requests or duration). "
    "Requests dropped at the deadline are excluded from the report, so the statistics cover the requests that "
    "completed rather than the whole dataset.",
)
@optgroup.option(
    "--warmup",
    type=int,
    default=2,
    help="Number of requests warm up benchmark.",
)
@optgroup.option(
    "--tp",
    type=int,
    default=1,
    help="tensor parallelism size",
)
@optgroup.option(
    "--pp",
    type=int,
    default=1,
    help="pipeline parallelism size",
)
@optgroup.option(
    "--ep",
    type=int,
    default=None,
    help="expert parallelism size",
)
@optgroup.group("Request Load Control Options",
                cls=MutuallyExclusiveOptionGroup,
                help="Limits how requests are loaded.")
@optgroup.option(
    "--beam_width",
    type=int,
    default=1,
    help="Number of search beams.",
)
@optgroup.option("--sampler_options",
                 type=click.Path(exists=True,
                                 readable=True,
                                 path_type=Path,
                                 resolve_path=True),
                 default=None,
                 help="Path to a YAML file that sets sampler options.")
@optgroup.option(
    "--concurrency",
    type=int,
    default=1,
    help=
    "Desired concurrency rate (number of requests processing at the same time), <=0 for no concurrency limit.",
)
@optgroup.group("Reporting Options",
                help="Options for reporting benchmark results.",
                cls=OptionGroup)
@optgroup.option(
    "--report_json",
    type=click.Path(dir_okay=False,
                    writable=True,
                    readable=False,
                    path_type=Path,
                    resolve_path=True),
    required=False,
    help="Path where report should be written to.",
)
@optgroup.option(
    "--iteration_log",
    type=click.Path(dir_okay=False,
                    writable=True,
                    readable=False,
                    path_type=Path,
                    resolve_path=True),
    required=False,
    help="Path where iteration logging is written to.",
)
@click.pass_obj
def latency_command(
    bench_env: BenchmarkEnvironment,
    **params,
) -> None:
    """Run a latency benchmark with TRT-LLM."""
    logger.info("Preparing to run latency benchmark...")

    # Parameters from CLI
    # Model, experiment, and engine params
    options = get_general_cli_options(params, bench_env)
    # Checked before the model is loaded so the mistake is reported in seconds
    # rather than after several minutes of startup.
    if options.duration is not None and options.concurrency <= 0:
        raise click.UsageError(
            "--duration requires a concurrency limit. Without one every request "
            "is submitted to the engine at once, so there is no point at which "
            "the deadline can be applied and the full dataset would run. Pass "
            "--concurrency N.")

    custom_tokenizer: str = params.get("custom_tokenizer", None)
    # Initialize the HF tokenizer for the specified model.
    tokenizer = initialize_tokenizer(options.checkpoint_path, custom_tokenizer,
                                     options.checkpoint_format)

    # Dataset Loading and Preparation
    with open(options.dataset_path, "r") as dataset:
        try:
            metadata, requests = create_dataset_from_stream(
                tokenizer,
                dataset,
                num_requests=options.num_requests,
                model_dir=options.checkpoint_path,
                model_type=options.model_type,
                modality=options.modality,
                max_input_seq_len_for_multimodal=options.max_input_len)
        except DatasetFormatError as e:
            raise click.UsageError(str(e))

        metadata.dataset_path = options.dataset_path

    has_multi_turn = any(request.is_multi_turn for request in requests)
    if has_multi_turn and options.modality is not None:
        raise click.UsageError(
            "Multi-turn latency benchmarking supports text conversations only.")

    if options.modality is None:
        # Log dataset info
        # NOTE: This table is only accurate for non-multimodal models.
        #       The accurate table for multimodal models will be logged after the benchmark is done.
        logger.info(metadata.get_summary_for_print())

    kwargs = {}
    if bench_env.checkpoint_path is None:
        snapshot_download(options.model, revision=bench_env.revision)

    exec_settings = get_settings(params, metadata, bench_env.model,
                                 bench_env.checkpoint_path)
    if not has_multi_turn:
        kwargs_max_sql = options.max_seq_len or metadata.max_sequence_length
        logger.info(f"Setting PyTorch max sequence length to {kwargs_max_sql}")
        kwargs["max_seq_len"] = kwargs_max_sql

    exec_settings["model"] = options.model
    exec_settings["revision"] = bench_env.revision
    engine_tokens = exec_settings["settings_config"]["max_num_tokens"]

    # Update configuration with runtime options
    exec_settings["settings_config"][
        "kv_cache_percent"] = options.kv_cache_percent
    exec_settings["settings_config"]["max_batch_size"] = 1
    exec_settings["settings_config"]["max_num_tokens"] = engine_tokens
    exec_settings["settings_config"]["beam_width"] = options.beam_width
    exec_settings["settings_config"]["chunking"] = False
    exec_settings["settings_config"][
        "scheduler_policy"] = CapacitySchedulerPolicy.GUARANTEED_NO_EVICT

    exec_settings["extra_llm_api_options"] = params.get("extra_llm_api_options")
    exec_settings["iteration_log"] = options.iteration_log
    exec_settings["explicit_cli_keys"] = collect_explicit_cli_keys()

    # Construct the runtime configuration dataclass.
    runtime_config = RuntimeConfig(**exec_settings)

    llm = None
    kwargs = kwargs | runtime_config.get_llm_args(
        infer_max_num_tokens=has_multi_turn)

    ignore_eos = True if runtime_config.decoding_config.decoding_mode == SpeculativeDecodingMode.NONE else False
    eos_id = tokenizer.eos_token_id if not ignore_eos else -1
    pad_id = tokenizer.pad_token_id if not ignore_eos else -1

    sampler_args = {
        "end_id": eos_id,
        "pad_id": pad_id,
        "n": options.beam_width,
        "use_beam_search": options.beam_width > 1
    }

    sampler_args = update_sampler_args_with_extra_options(
        sampler_args, params.pop("sampler_options"))
    sampling_params = SamplingParams(**sampler_args)

    if has_multi_turn:
        if options.max_seq_len is not None:
            kwargs["max_seq_len"] = options.max_seq_len
        if kwargs.get("max_num_tokens") is None:
            try:
                token_budget = _multi_turn_token_budget(requests, tokenizer,
                                                       sampling_params.n)
            except Exception as exc:
                raise click.UsageError(
                    "Cannot estimate the multi-turn token budget. "
                    "Set max_num_tokens in --config.") from exc
            kwargs["max_num_tokens"] = max(
                token_budget, runtime_config.settings_config.max_num_tokens)
    kwargs['backend'] = options.backend
    if bench_env.telemetry_config is not None:
        kwargs["telemetry_config"] = bench_env.telemetry_config

    runtime_config.settings_config.max_batch_size = kwargs.get(
        "max_batch_size", runtime_config.settings_config.max_batch_size)
    if kwargs.get("max_num_tokens") is not None:
        runtime_config.settings_config.max_num_tokens = kwargs["max_num_tokens"]

    # Set environment variables for setting runtime options.
    default_env_overrides = {
        "TRTLLM_ENABLE_MMHA_MULTI_BLOCK_DEBUG": "1",
        "TRTLLM_MMHA_KERNEL_BLOCK_SIZE": "256",
        "FORCE_MULTI_BLOCK_MODE": "1",
        "TRTLLM_ENABLE_PDL": "1",
    }
    # Update defaults with existing overrides (user preference takes priority)
    default_env_overrides.update(kwargs.get("env_overrides", {}))
    kwargs["env_overrides"] = default_env_overrides

    try:
        logger.info("Setting up latency benchmark.")

        llm = get_llm(runtime_config, kwargs)
        startup_metrics = llm.startup_metrics
        engine_config = (llm._executor.get_engine_config()
                         if llm._executor else {})

        post_proc_params = None  # No detokenization
        multi_turn_tokenizer = tokenizer if has_multi_turn else None

        # Perform warmup if requested.
        if options.warmup > 0:
            logger.info("Setting up for warmup...")
            warmup_dataset = generate_warmup_dataset(requests, options.warmup)
            logger.info("Running warmup.")
            asyncio.run(
                async_benchmark(llm,
                                sampling_params,
                                post_proc_params,
                                warmup_dataset,
                                False,
                                options.concurrency,
                                modality=options.modality,
                                tokenizer=multi_turn_tokenizer))
            # WAR: IterationResult is a singleton tied to the executor.
            # Since the benchmark calls asyncio.run() multiple times (e.g., during warmup),
            # we must reset it to ensure it attaches to the correct event loop.
            llm._executor._iter_stats_result = None
            logger.info("Warmup done.")

        iteration_writer = options.iteration_writer
        with iteration_writer.capture():
            statistics = asyncio.run(
                async_benchmark(llm,
                                sampling_params,
                                post_proc_params,
                                requests,
                                True,
                                options.concurrency,
                                iteration_writer.full_address,
                                modality=options.modality,
                                tokenizer=multi_turn_tokenizer,
                                duration=options.duration))

        logger.info("Benchmark done. Reporting results...")

        if options.modality is not None:
            # For multimodal models, we need to update the metadata with the correct input lengths
            metadata = update_metadata_for_multimodal(metadata, statistics)

        report_utility = ReportUtility(statistics,
                                       metadata,
                                       runtime_config,
                                       logger,
                                       kwargs,
                                       True,
                                       startup_metrics=startup_metrics,
                                       engine_config=engine_config)
        # Generate reports for statistics, output tokens, and request info.
        generate_json_report(options.report_json,
                             report_utility.get_statistics_dict)
        generate_json_report(
            options.output_json,
            partial(report_utility.get_output_tokens, tokenizer))
        generate_json_report(
            options.request_json,
            partial(report_utility.get_request_info, tokenizer))
        report_utility.report_statistics()
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt, exiting benchmark...")
    finally:
        if llm is not None:
            llm.shutdown()

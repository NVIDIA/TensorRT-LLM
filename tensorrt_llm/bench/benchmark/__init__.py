# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path
from typing import Callable, Dict, Optional, Set

import yaml
from pydantic import AliasChoices, BaseModel, Field

from tensorrt_llm import LLM as PyTorchLLM
from tensorrt_llm._torch.mmap_utils import is_on_lustre, lustre_lock_max_age_ms
from tensorrt_llm._torch.pyexecutor.config_utils import load_pretrained_config
from tensorrt_llm.bench.benchmark.utils.processes import IterationWriter
from tensorrt_llm.bench.dataclasses.configuration import RuntimeConfig
from tensorrt_llm.bench.dataclasses.general import BenchmarkEnvironment
from tensorrt_llm.bench.tuning.settings import get_model_config
from tensorrt_llm.checkpoint_format import CheckpointFormat
from tensorrt_llm.commands.utils import \
    collect_explicit_cli_keys as _collect_explicit_cli_keys
from tensorrt_llm.llmapi.utils import download_hf_model
from tensorrt_llm.logger import logger

# Map trtllm-bench Click parameter names to the LlmArgs field name (or
# merge-function CLI scalar name) used by `update_llm_args_with_extra_options`.
# `--beam_width` is intentionally absent: it feeds SamplingParams, not
# llm_args, so it must not participate in the CLI-vs-YAML precedence.
_BENCH_CLICK_TO_LLM_ARG = {
    "tp": "tensor_parallel_size",
    "pp": "pipeline_parallel_size",
    "ep": "moe_expert_parallel_size",
    "cluster_size": "moe_cluster_parallel_size",
    "kv_cache_free_gpu_mem_fraction": "free_gpu_memory_fraction",
    "enable_chunked_context": "enable_chunked_prefill",
}


def collect_explicit_cli_keys() -> Set[str]:
    """Return CLI flag names the user typed, translated to LlmArgs field names.

    Thin trtllm-bench-specific wrapper around the shared
    `tensorrt_llm.commands.utils.collect_explicit_cli_keys` helper.
    """
    return _collect_explicit_cli_keys(exclude=("extra_llm_api_options",
                                               "config"),
                                      translate=_BENCH_CLICK_TO_LLM_ARG)


class GeneralExecSettings(BaseModel):
    model_config = {
        "extra": "ignore"
    }  # Ignore extra fields not defined in the model

    backend: str = Field(
        default="pytorch",
        description="The backend to use when running benchmarking")
    beam_width: int = Field(default=1, description="Number of search beams")
    model_path: Optional[Path] = Field(default=None,
                                       description="Path to model checkpoint")
    checkpoint_format: Optional[str] = Field(
        default=None,
        description="Checkpoint format that extra_llm_api_options names")
    concurrency: int = Field(
        default=-1, description="Desired concurrency rate, <=0 for no limit")
    dataset_path: Optional[Path] = Field(default=None,
                                         validation_alias=AliasChoices(
                                             "dataset_path", "dataset"),
                                         description="Path to dataset file")
    duration: Optional[int] = Field(default=None,
                                    description="Maximum run time in seconds")
    eos_id: int = Field(
        default=-1, description="End-of-sequence token ID, -1 to disable EOS")
    iteration_log: Optional[Path] = Field(
        default=None, description="Path where iteration logging is written")
    kv_cache_percent: float = Field(
        default=0.90,
        validation_alias=AliasChoices("kv_cache_percent",
                                      "kv_cache_free_gpu_mem_fraction"),
        description="Percentage of memory for KV Cache after model load")
    max_input_len: int = Field(default=4096,
                               description="Maximum input sequence length")
    max_seq_len: Optional[int] = Field(default=None,
                                       description="Maximum sequence length")
    modality: Optional[str] = Field(
        default=None, description="Modality of multimodal requests")
    model: Optional[str] = Field(default=None, description="Model name or path")
    num_requests: int = Field(
        default=0, description="Number of requests to cap benchmark run at")
    output_json: Optional[Path] = Field(
        default=None, description="Path where output should be written")
    report_json: Optional[Path] = Field(
        default=None, description="Path where report should be written")
    request_json: Optional[Path] = Field(
        default=None,
        description="Path where per request information is written")
    streaming: bool = Field(default=False,
                            description="Whether to use streaming mode")
    warmup: int = Field(default=2,
                        description="Number of requests to warm up benchmark")

    @property
    def iteration_writer(self) -> IterationWriter:
        return IterationWriter(self.iteration_log)

    @property
    def model_type(self) -> str:
        # A Mistral-native checkpoint keeps its configuration in params.json, which
        # the Hugging Face config lookup does not read.
        if self.checkpoint_format in (CheckpointFormat.MISTRAL,
                                      CheckpointFormat.MISTRAL_LARGE_3):
            return load_pretrained_config(
                self.checkpoint_path,
                trust_remote_code=True,
                checkpoint_format=self.checkpoint_format).model_type
        return get_model_config(self.model, self.checkpoint_path).model_type

    @property
    def checkpoint_path(self) -> Path:
        return self.model_path or self.model


_RELEASE_CHECKPOINT_PAGE_CACHE_ENV = "TRTLLM_RELEASE_CHECKPOINT_PAGE_CACHE"
# A Lustre client that drops the cached pages of a file whose lock nothing has
# used for this long, or less, drops the checkpoint while the benchmark runs.
_MAX_LUSTRE_LOCK_AGE_MS = 10 * 60 * 1000


def _release_checkpoint_page_cache_by_default(kwargs: dict) -> None:
    """Release the page cache of a checkpoint directory on Lustre once loaded.

    The Lustre client of a node drops the cached pages of a file whose lock
    nothing has used for ``lru_max_age``. If that is 10 minutes or less, the
    checkpoint's pages are dropped while the benchmark runs, and the page
    migration that follows slows its steps. Setting
    ``TRTLLM_RELEASE_CHECKPOINT_PAGE_CACHE=1`` in ``env_overrides``, which
    every rank applies before loading, moves both into startup. A value set in
    the environment or in ``env_overrides`` is kept. This node's Lustre
    settings decide for every rank.

    Args:
        kwargs: The keyword arguments of the LLM constructor, updated in place.
    """
    if _RELEASE_CHECKPOINT_PAGE_CACHE_ENV in os.environ:
        return
    env_overrides = kwargs.get("env_overrides") or {}
    if _RELEASE_CHECKPOINT_PAGE_CACHE_ENV in env_overrides:
        return
    checkpoint = kwargs.get("model")
    if not isinstance(checkpoint, (str, os.PathLike)):
        return
    max_age_ms = lustre_lock_max_age_ms()
    if (max_age_ms is None or max_age_ms > _MAX_LUSTRE_LOCK_AGE_MS
            or not os.path.isdir(checkpoint)
            or not is_on_lustre(os.fspath(checkpoint))):
        return
    logger.info(
        f"Setting {_RELEASE_CHECKPOINT_PAGE_CACHE_ENV}=1: the checkpoint is on "
        "Lustre, whose client on this node drops the cached pages of a file "
        f"whose lock nothing has used for {max_age_ms / 1000:.0f} s, which "
        "would land in the benchmark. Set it to 0 to keep them cached.")
    kwargs["env_overrides"] = {
        **env_overrides, _RELEASE_CHECKPOINT_PAGE_CACHE_ENV: "1"
    }


def get_llm(runtime_config: RuntimeConfig, kwargs: dict):
    """Create and return an appropriate LLM instance based on the backend configuration.

    Args:
        runtime_config: Runtime configuration containing backend selection and settings.
        kwargs: Additional keyword arguments to pass to the LLM constructor.

    Returns:
        An instance of the appropriate LLM class for the specified backend.
    """
    llm_cls = PyTorchLLM

    if runtime_config.iteration_log is not None:
        kwargs["enable_iter_perf_stats"] = True

    _release_checkpoint_page_cache_by_default(kwargs)

    if runtime_config.backend == 'pytorch':
        llm_cls = PyTorchLLM

    llm = llm_cls(**kwargs)
    return llm


def get_general_cli_options(
        params: Dict, bench_env: BenchmarkEnvironment) -> GeneralExecSettings:
    """Get general execution settings from command line parameters.

    A Mistral-native checkpoint is read from its local files, as the LLM API reads
    it. Without --model_path, its model name is therefore downloaded here, and
    `bench_env.checkpoint_path` is set to the snapshot directory.

    Args:
        params: Dictionary of command line parameters.
        bench_env: Benchmark environment containing model and checkpoint information.

    Returns:
        An instance of GeneralExecSettings containing general execution settings.
    """
    # Create a copy of params to avoid modifying the original
    settings_dict = params.copy()

    # Add derived values that need to be computed from bench_env
    model_path = bench_env.checkpoint_path
    model = bench_env.model
    # Override/add the computed values
    settings_dict.update({
        "model_path": model_path,
        "model": model,
    })

    # The checkpoint format extra_llm_api_options names decides how the model's
    # config is read.
    extra_llm_api_options = params.get("extra_llm_api_options")
    if extra_llm_api_options:
        with open(extra_llm_api_options) as f:
            llm_args_dict = yaml.safe_load(f)
        if isinstance(llm_args_dict, dict):
            settings_dict["checkpoint_format"] = llm_args_dict.get(
                "checkpoint_format")

    if model_path is None and settings_dict.get("checkpoint_format") in (
            CheckpointFormat.MISTRAL, CheckpointFormat.MISTRAL_LARGE_3):
        bench_env.checkpoint_path = download_hf_model(model, bench_env.revision)
        settings_dict["model_path"] = bench_env.checkpoint_path

    # Create and return the settings object, ignoring any extra fields
    return GeneralExecSettings(**settings_dict)


def generate_json_report(report_path: Optional[Path], func: Callable):
    if report_path is None:
        logger.debug("No report path provided, skipping report generation.")
    else:
        logger.info(f"Writing report information to {report_path}...")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w") as f:
            f.write(json.dumps(func(), indent=4))
        logger.info(f"Report information written to {report_path}.")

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
import io
import json
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import get_args
from unittest import mock

import pynvml
import pytest
import torch
from safetensors.torch import save_file

from tensorrt_llm._torch.pyexecutor.config_utils import load_pretrained_config
from tensorrt_llm.bench import benchmark as benchmark_module
from tensorrt_llm.bench.benchmark import get_general_cli_options
from tensorrt_llm.bench.benchmark.utils.general import get_settings
from tensorrt_llm.bench.dataclasses.configuration import RuntimeConfig
from tensorrt_llm.bench.dataclasses.general import BenchmarkEnvironment, DatasetMetadata
from tensorrt_llm.bench.dataclasses.reporting import PerfItemTuple, ReportUtility, StatsKeeper
from tensorrt_llm.bench.dataclasses.statistics import PercentileStats
from tensorrt_llm.bench.tuning import heuristics
from tensorrt_llm.bench.tuning import utils as tuning_utils
from tensorrt_llm.bench.tuning.dataclasses import NemotronHybridConfig
from tensorrt_llm.bench.tuning.settings import load_runtime_model_config
from tensorrt_llm.bench.utils import VALID_QUANT_ALGOS
from tensorrt_llm.bench.utils.data import (
    DatasetFormatError,
    create_dataset_from_stream,
    initialize_tokenizer,
)
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.llmapi import CudaGraphConfig
from tensorrt_llm.llmapi.llm_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only


class _FakeTokenizer:
    """Minimal tokenizer stub for testing create_dataset_from_stream."""

    def __call__(self, text, **kwargs):
        ids = list(range(len(text.split())))
        return {"input_ids": ids}

    def encode(self, text, **kwargs):
        return list(range(len(text.split())))


def _benchmark_runtime_config(backend: str) -> RuntimeConfig:
    return RuntimeConfig(
        model="model",
        sw_version="test",
        settings_config={"max_batch_size": 8, "max_num_tokens": 128},
        mapping={
            "pp_size": 1,
            "tp_size": 1,
            "gpus_per_node": 1,
            "moe_ep_size": 1,
            "moe_cluster_size": 1,
        },
        decoding_config={},
        performance_options={
            "pytorch_config": {
                "cuda_graph_config": {"batch_sizes": [1, 2]},
                "disable_overlap_scheduler": True,
            },
        },
        backend=backend,
    )


@pytest.mark.parametrize("policy", [None, "GUARANTEED_NO_EVICT"])
def test_scheduler_policy_is_passed_only_when_set(policy) -> None:
    """An unset policy stays out of the scheduler config, which the V2 scheduler requires."""
    from tensorrt_llm.bench.dataclasses.configuration import ExecutorSettingsConfig

    settings = ExecutorSettingsConfig(max_batch_size=8, max_num_tokens=256, scheduler_policy=policy)
    scheduler_config = settings.get_scheduler_config()

    assert ("capacity_scheduler_policy" in scheduler_config.model_fields_set) is (
        policy is not None
    )
    if policy is not None:
        assert scheduler_config.capacity_scheduler_policy.value == policy


def test_runtime_config_omits_legacy_trt_args():
    llm_args = _benchmark_runtime_config("pytorch").get_llm_args()

    assert "extended_runtime_perf_knob_config" not in llm_args
    assert "batching_type" not in llm_args


def test_runtime_config_preserves_pytorch_performance_options():
    llm_args = _benchmark_runtime_config("pytorch").get_llm_args()

    assert llm_args["cuda_graph_config"] == {"batch_sizes": [1, 2]}
    assert llm_args["disable_overlap_scheduler"] is True


@pytest.mark.parametrize("capacity", [1, 3, 17, 65])
@pytest.mark.parametrize(
    "graph_options",
    [None, {}, {"enable_padding": True}, {"batch_sizes": []}, {"batch_sizes": None}],
    ids=["unspecified", "empty", "padding", "empty-sizes", "unset-sizes"],
)
def test_runtime_graph_defaults_follow_effective_capacity(
    capacity: int, graph_options: dict | None
) -> None:
    config = _benchmark_runtime_config("pytorch")
    config.settings_config.max_batch_size = capacity
    options = config.performance_options.pytorch_config
    if graph_options is None:
        del options["cuda_graph_config"]
    else:
        options["cuda_graph_config"] = deepcopy(graph_options)

    llm_args = config.get_llm_args()
    graph = CudaGraphConfig(**llm_args["cuda_graph_config"])

    assert graph.max_batch_size == capacity, "Graph defaults must follow runtime capacity"
    assert graph.batch_sizes
    assert graph.batch_sizes[-1] == capacity
    assert all(0 < size <= capacity for size in graph.batch_sizes)
    if graph_options and "enable_padding" in graph_options:
        assert graph.enable_padding is graph_options["enable_padding"]


@pytest.mark.parametrize("capacity", [3, 17, 65])
@pytest.mark.parametrize("explicit_kind", ["maximum", "sizes", "both"])
def test_runtime_graph_preserves_explicit_capture_domain(capacity: int, explicit_kind: str) -> None:
    config = _benchmark_runtime_config("pytorch")
    config.settings_config.max_batch_size = capacity
    capture_maximum = capacity + 2
    sizes = [capture_maximum, 1, capacity]
    graph_options = {"enable_padding": True}
    if explicit_kind in {"maximum", "both"}:
        graph_options["max_batch_size"] = capture_maximum
    if explicit_kind in {"sizes", "both"}:
        graph_options["batch_sizes"] = sizes
    config.performance_options.pytorch_config["cuda_graph_config"] = graph_options

    llm_args = config.get_llm_args()
    graph = CudaGraphConfig(**llm_args["cuda_graph_config"])

    assert graph.max_batch_size == capture_maximum, "Explicit graph maximum must take precedence"
    assert graph.enable_padding is True
    if explicit_kind in {"sizes", "both"}:
        assert graph.batch_sizes == sorted(sizes), "Explicit capture sizes must be preserved"
    else:
        assert graph.batch_sizes[-1] == capture_maximum
        assert all(0 < size <= capture_maximum for size in graph.batch_sizes)


def test_runtime_graph_none_disables_capture() -> None:
    config = _benchmark_runtime_config("pytorch")
    config.performance_options.pytorch_config["cuda_graph_config"] = None

    assert config.get_llm_args()["cuda_graph_config"] is None


def test_runtime_graph_zero_retains_public_default_sentinel() -> None:
    config = _benchmark_runtime_config("pytorch")
    config.performance_options.pytorch_config["cuda_graph_config"] = {"max_batch_size": 0}

    graph_options = config.get_llm_args()["cuda_graph_config"]
    assert graph_options["max_batch_size"] == 0, "Zero is an explicit public default sentinel"
    graph = CudaGraphConfig(**graph_options)
    assert graph.max_batch_size > 0
    assert graph.batch_sizes == CudaGraphConfig(max_batch_size=0).batch_sizes


def test_runtime_graph_defaults_do_not_mutate_repeated_calls() -> None:
    config = _benchmark_runtime_config("pytorch")
    config.performance_options.pytorch_config["cuda_graph_config"] = {"enable_padding": True}
    original_options = deepcopy(config.performance_options.pytorch_config)
    capacities = [3, 17, 5]
    graphs = []

    for capacity in capacities:
        config.settings_config.max_batch_size = capacity
        graph_options = config.get_llm_args()["cuda_graph_config"]
        graphs.append(CudaGraphConfig(**graph_options))
        assert config.performance_options.pytorch_config == original_options, (
            "Deriving graph defaults must not mutate reusable performance options"
        )

    assert [graph.max_batch_size for graph in graphs] == capacities
    assert [graph.batch_sizes[-1] for graph in graphs] == capacities


@pytest.mark.parametrize("explicit_capacity", [False, True])
@pytest.mark.parametrize("graph_source", ["performance", "yaml"])
def test_runtime_graph_defaults_follow_yaml_cli_capacity_priority(
    tmp_path: Path, explicit_capacity: bool, graph_source: str
) -> None:
    config = _benchmark_runtime_config("pytorch")
    cli_capacity, yaml_capacity = 5, 19
    config.settings_config.max_batch_size = cli_capacity
    config.performance_options.pytorch_config["cuda_graph_config"] = {"enable_padding": True}
    yaml_text = f"max_batch_size: {yaml_capacity}\n"
    if graph_source == "yaml":
        yaml_text += "cuda_graph_config:\n  enable_padding: false\n"
    options_path = tmp_path / "runtime.yaml"
    options_path.write_text(yaml_text)
    config.extra_llm_api_options = str(options_path)
    config.explicit_cli_keys = {"max_batch_size"} if explicit_capacity else set()
    expected_capacity = cli_capacity if explicit_capacity else yaml_capacity

    llm_args = config.get_llm_args()
    graph = CudaGraphConfig(**llm_args["cuda_graph_config"])

    assert llm_args["max_batch_size"] == expected_capacity
    assert graph.max_batch_size == expected_capacity, (
        "Graph defaults must follow the final capacity"
    )
    assert graph.batch_sizes[-1] == expected_capacity
    assert graph.enable_padding is (graph_source == "performance")


@pytest.mark.parametrize("explicit_graph", [False, True])
def test_runtime_graph_yaml_cli_graph_priority(tmp_path: Path, explicit_graph: bool) -> None:
    config = _benchmark_runtime_config("pytorch")
    cli_sizes, yaml_sizes = [1, 3], [2, 7]
    config.performance_options.pytorch_config["cuda_graph_config"] = {"batch_sizes": cli_sizes}
    options_path = tmp_path / "graphs.yaml"
    options_path.write_text(f"cuda_graph_config:\n  batch_sizes: {yaml_sizes}\n")
    config.extra_llm_api_options = str(options_path)
    config.explicit_cli_keys = {"cuda_graph_config"} if explicit_graph else set()
    expected_sizes = cli_sizes if explicit_graph else yaml_sizes

    graph = CudaGraphConfig(**config.get_llm_args()["cuda_graph_config"])

    assert graph.batch_sizes == expected_sizes
    assert graph.max_batch_size == max(expected_sizes)


def test_format_startup_metrics() -> None:
    output = ReportUtility._format_startup_metrics(
        {
            "executor_startup_seconds": 0.5,
            "startup_collection_complete": False,
            "model_loader": {
                "checkpoint_preparation_seconds": 1.25,
                "checkpoint_loader_kind": "HfCheckpointLoader",
                "weight_loading": {
                    "total_model_loading_seconds": 2.5,
                },
            },
        }
    )

    assert "= STARTUP METRICS\n" in output
    assert "executor_startup_seconds: 0.5000\n" in output
    assert "startup_collection_complete: False\n" in output
    assert "model_loader.checkpoint_preparation_seconds: 1.2500\n" in output
    assert "model_loader.checkpoint_loader_kind: HfCheckpointLoader\n" in output
    assert "model_loader.weight_loading.total_model_loading_seconds: 2.5000\n" in output
    assert ReportUtility._format_startup_metrics({}) == ""


@pytest.mark.parametrize(
    ("torch_dtype", "kv_algo", "quant_algo", "expected"),
    [
        (
            torch.bfloat16,
            QuantAlgo.NVFP4,
            QuantAlgo.FP8_BLOCK_SCALES,
            {
                "dtype": "bfloat16",
                "kv_cache_dtype": "NVFP4",
                "quantization": "FP8_BLOCK_SCALES",
            },
        ),
        (
            torch.float16,
            None,
            None,
            {"dtype": "float16", "kv_cache_dtype": None, "quantization": None},
        ),
    ],
)
def test_report_engine_config_from_worker(
    monkeypatch: pytest.MonkeyPatch,
    torch_dtype: torch.dtype,
    kv_algo: QuantAlgo | None,
    quant_algo: QuantAlgo | None,
    expected: dict[str, str | None],
) -> None:
    monkeypatch.setattr(ReportUtility, "_query_gpu_info", lambda _self: None)

    worker = object.__new__(BaseWorker)
    worker.doing_shutdown = True
    worker.engine = SimpleNamespace(
        model_engine=SimpleNamespace(
            model=SimpleNamespace(
                model_config=SimpleNamespace(
                    torch_dtype=torch_dtype,
                    quant_config=SimpleNamespace(
                        kv_cache_quant_algo=kv_algo, quant_algo=quant_algo
                    ),
                )
            )
        )
    )

    keeper = StatsKeeper()
    keeper.register_request_perf_item(_perf_item(0, num_out=4, decoding_iteration=3))
    lengths = PercentileStats.from_iterable([8])
    rt_cfg = _benchmark_runtime_config("pytorch")
    rt_cfg.model = "nonexistent/checkpoint"
    rt_cfg.mapping["world_size"] = 1
    report = ReportUtility(
        keeper,
        DatasetMetadata(
            isl_stats=lengths, osl_stats=lengths, seq_len_stats=lengths, num_requests=1
        ),
        rt_cfg,
        mock.MagicMock(),
        {},
        engine_config=worker.get_engine_config(),
    )
    engine = report.get_statistics_dict()["engine"]
    assert {k: engine[k] for k in expected} == expected


@pytest.mark.parametrize(
    "policy, kv_cache_config, scheduler_config, expected",
    [
        (None, {}, "cli", "MAX_UTILIZATION"),
        (None, {"use_kv_cache_manager_v2": False}, "cli", "GUARANTEED_NO_EVICT"),
        ("GUARANTEED_NO_EVICT", {}, "cli", "GUARANTEED_NO_EVICT"),
        (None, {}, {"capacity_scheduler_policy": "GUARANTEED_NO_EVICT"}, "GUARANTEED_NO_EVICT"),
        (None, {}, {"capacity_scheduler_policy": "not_a_policy"}, "not_a_policy"),
        # A YAML scheduler_config replaces the command-line one wholesale.
        (
            "MAX_UTILIZATION",
            {},
            {"capacity_scheduler_policy": "GUARANTEED_NO_EVICT"},
            "GUARANTEED_NO_EVICT",
        ),
        (
            "GUARANTEED_NO_EVICT",
            {},
            {"context_chunking_policy": "FIRST_COME_FIRST_SERVED"},
            "MAX_UTILIZATION",
        ),
        (None, {}, None, "MAX_UTILIZATION"),
    ],
    ids=[
        "implicit_v2",
        "implicit_v1",
        "explicit",
        "yaml",
        "yaml_unparsed",
        "yaml_overrides_flag",
        "yaml_without_policy_drops_flag",
        "no_scheduler_config",
    ],
)
def test_report_shows_the_policy_the_manager_runs(
    monkeypatch, policy, kv_cache_config, scheduler_config, expected
) -> None:
    monkeypatch.setattr(ReportUtility, "_query_gpu_info", lambda _self: None)
    keeper = StatsKeeper()
    keeper.register_request_perf_item(_perf_item(0, num_out=4, decoding_iteration=3))
    lengths = PercentileStats.from_iterable([8])
    rt_cfg = _benchmark_runtime_config("pytorch")
    rt_cfg.model = "nonexistent/checkpoint"
    rt_cfg.mapping["world_size"] = 1
    rt_cfg.settings_config.scheduler_policy = policy
    if scheduler_config == "cli":
        scheduler_config = rt_cfg.settings_config.get_scheduler_config()
    report = ReportUtility(
        keeper,
        DatasetMetadata(
            isl_stats=lengths, osl_stats=lengths, seq_len_stats=lengths, num_requests=1
        ),
        rt_cfg,
        mock.MagicMock(),
        {"kv_cache_config": kv_cache_config, "scheduler_config": scheduler_config},
    )

    assert report.get_statistics_dict()["world_info"]["scheduling_policy"] == expected


def test_empty_stream_raises_dataset_format_error():
    tokenizer = _FakeTokenizer()
    empty_stream = io.StringIO("")

    with pytest.raises(DatasetFormatError, match="No data was read from the dataset stream"):
        create_dataset_from_stream(tokenizer, empty_stream)


def test_initialize_tokenizer_routes_through_transformers_tokenizer():
    """``initialize_tokenizer`` must call ``TransformersTokenizer.from_pretrained``.

    Routing through ``TransformersTokenizer`` is what lets ``trtllm-bench``
    inherit the post-load fixes (e.g. ``maybe_fix_byte_level_tokenizer``,
    which prevents DeepSeek-V3 from loading with a Metaspace pre-tokenizer
    that silently strips spaces -- "hello world" -> "helloworld" -- on
    transformers >= 5.x). Without this routing the bench would see a
    different tokenizer than the rest of TRT-LLM uses.
    """
    inner = mock.MagicMock()
    inner.pad_token_id = 0  # already set => add_special_tokens not invoked
    wrapper = mock.MagicMock(tokenizer=inner)

    with mock.patch(
        "tensorrt_llm.bench.utils.data.TransformersTokenizer.from_pretrained", return_value=wrapper
    ) as routed:
        out = initialize_tokenizer("dummy/model")

    routed.assert_called_once_with("dummy/model", padding_side="left", trust_remote_code=True)
    # Bench code uses the raw HF tokenizer (calls __call__, encode,
    # add_special_tokens on it), so the wrapper must be peeled off.
    assert out is inner


def test_int8_not_offered_as_bench_quant_choice() -> None:
    # INT8 is unsupported by the build path, so it must not be advertised as a
    # trtllm-bench --quantization choice (issue #7091).
    assert f"{QuantAlgo.INT8}" not in get_args(VALID_QUANT_ALGOS)


@pytest.mark.parametrize(
    "values, weights, expected_average",
    [
        # No weights -> plain arithmetic mean (backward compatible).
        ([1.0, 2.0, 3.0, 4.0], None, 2.5),
        # Weighted mean: sum(w * v) / sum(w).
        ([0.5, 1.0], [1.0, 3.0], 0.875),
        # The heavy (large-weight) value pulls the average toward itself
        # instead of being equally weighted (0.75 -> 0.63).
        ([0.9, 0.6], [10, 90], 0.63),
        # Uniform weights reproduce the unweighted mean.
        ([2.0, 4.0, 6.0, 8.0], [5.0, 5.0, 5.0, 5.0], 5.0),
        # Zero total weight must not divide by zero; fall back to plain mean.
        ([1.0, 2.0, 3.0], [0.0, 0.0, 0.0], 2.0),
    ],
)
def test_weighted_average(values, weights, expected_average):
    stats = PercentileStats.from_iterable(values, weights=weights)
    assert stats.average == pytest.approx(expected_average)


def test_weights_only_affect_average():
    """Weights adjust the average but never the percentiles/min/max."""
    values = [1.0, 2.0, 3.0, 4.0]
    weighted = PercentileStats.from_iterable(values, weights=[1.0, 100.0, 1.0, 1.0])
    unweighted = PercentileStats.from_iterable(values)
    assert weighted.average != pytest.approx(unweighted.average)
    assert (
        weighted.p50,
        weighted.p90,
        weighted.p95,
        weighted.p99,
        weighted.minimum,
        weighted.maximum,
    ) == (
        unweighted.p50,
        unweighted.p90,
        unweighted.p95,
        unweighted.p99,
        unweighted.minimum,
        unweighted.maximum,
    )


def test_mismatched_weights_length_raises():
    """zip(strict=True) rejects mismatched values/weights lengths."""
    with pytest.raises(ValueError):
        PercentileStats.from_iterable([1.0, 2.0, 3.0], weights=[1.0, 2.0])


def _perf_item(rid, num_out, decoding_iteration, start_ns=0):
    """Build a final PerfItemTuple for a single request.

    ``num_total_output_tokens`` is ``len(tokens)``, so ``tokens`` is sized to
    ``num_out``; ``decoding_iteration`` maps onto ``RequestRecord.decode_iteration``.
    ``start_ns`` is the issue timestamp in nanoseconds.
    """
    return PerfItemTuple(
        start_timestamp=start_ns,
        end_timestamp=start_ns + 1000,
        request_id=rid,
        num_input_tokens=8,
        response_is_final=True,
        error=False,
        tokens=list(range(num_out)),
        decoding_iteration=decoding_iteration,
        time_on_first_token=start_ns + 100,
    )


@pytest.mark.parametrize(
    "start_times_ns, expected_req_per_s",
    [
        # Three requests issued 0.5 s apart: two intervals in one second.
        ([0, 500_000_000, 1_000_000_000], 2.0),
        # A single request spans no interval, so no rate can be measured.
        ([0], 0.0),
    ],
)
def test_issue_rate_is_requests_per_second(start_times_ns, expected_req_per_s):
    keeper = StatsKeeper()
    for rid, start_ns in enumerate(start_times_ns):
        keeper.register_request_perf_item(
            _perf_item(rid, num_out=4, decoding_iteration=3, start_ns=start_ns)
        )

    stats = keeper.generate_statistics_summary(max_draft_tokens=0, batch_size=1)

    assert ReportUtility.convert_rate_to_s(stats.issue_rate_ns) == pytest.approx(expected_req_per_s)


def test_acceptance_length_weighted_by_iterations():
    """AR/AL averages are weighted by per-request decoding iterations.

    AL_i = num_total_output_tokens / (decode_iteration + 1), weighted by the
    iteration count (decode_iteration + 1). A short request has high AL but few
    iterations; a long request has low AL but many iterations, so it dominates.
    """
    keeper = StatsKeeper()
    # short request: AL = 10 / 2 = 5.0 over 2 iterations
    keeper.register_request_perf_item(_perf_item(0, num_out=10, decoding_iteration=1))
    # long request: AL = 300 / 200 = 1.5 over 200 iterations
    keeper.register_request_perf_item(_perf_item(1, num_out=300, decoding_iteration=199))

    stats = keeper.generate_statistics_summary(max_draft_tokens=3, batch_size=1)

    # iteration-weighted mean: weights are (decode_iteration + 1).
    weighted = (2 * 5.0 + 200 * 1.5) / (2 + 200)
    assert stats.acceptance_length_percentiles.average == pytest.approx(weighted)

    # Design intent: under iteration weighting the per-request AL average
    # equals the globally-computed acceptance_length
    # (= sum(output_tokens) / total_decoding_iterations). This would fail under
    # output-token weighting.
    assert stats.acceptance_length_percentiles.average == pytest.approx(stats.acceptance_length)


def _patch_nvml(monkeypatch, get_memory_info):
    """Replace the NVML calls and logger used by get_device_memory; record init/shutdown."""
    calls = []
    nvml = tuning_utils.pynvml
    monkeypatch.setattr(nvml, "nvmlInit", lambda: calls.append("init"))
    monkeypatch.setattr(nvml, "nvmlShutdown", lambda: calls.append("shutdown"))
    monkeypatch.setattr(nvml, "nvmlDeviceGetHandleByIndex", lambda index: f"handle{index}")
    monkeypatch.setattr(nvml, "nvmlDeviceGetMemoryInfo", get_memory_info)
    bench_logger = mock.Mock()
    monkeypatch.setattr(tuning_utils, "logger", bench_logger, raising=False)
    # Ignore the cgroup of the machine running the tests.
    monkeypatch.setattr(tuning_utils, "_CGROUP_MEMORY_LIMIT_FILES", ())
    return calls, bench_logger


def _raise_nvml(error_code):
    def get_memory_info(handle):
        # NVMLError.__new__ returns the matching subclass, e.g. NVMLError_NotSupported.
        raise pynvml.NVMLError(error_code)

    return get_memory_info


def test_get_device_memory_reports_nvml_total(monkeypatch):
    calls, bench_logger = _patch_nvml(
        monkeypatch, lambda handle: SimpleNamespace(total=80 * 1024**3, free=0, used=0)
    )
    with mock.patch("psutil.virtual_memory") as virtual_memory:
        assert tuning_utils.get_device_memory() == pytest.approx(80.0)
    virtual_memory.assert_not_called()
    bench_logger.warning.assert_not_called()
    assert calls == ["init", "shutdown"]


def test_get_device_memory_falls_back_when_nvml_memory_not_supported(monkeypatch):
    """Unified-memory GPUs such as DGX Spark (GB10) do not report memory through NVML."""
    calls, bench_logger = _patch_nvml(monkeypatch, _raise_nvml(pynvml.NVML_ERROR_NOT_SUPPORTED))
    with mock.patch(
        "psutil.virtual_memory", return_value=SimpleNamespace(total=128 * 1024**3)
    ) as virtual_memory:
        assert tuning_utils.get_device_memory() == pytest.approx(128.0)
    virtual_memory.assert_called_once_with()
    bench_logger.warning.assert_called_once()
    assert "128.00 GiB" in bench_logger.warning.call_args.args[0]
    assert calls == ["init", "shutdown"]


def test_get_device_memory_shuts_down_nvml_on_other_errors(monkeypatch):
    calls, bench_logger = _patch_nvml(monkeypatch, _raise_nvml(pynvml.NVML_ERROR_UNKNOWN))
    # pyrefly: ignore [missing-attribute]
    with pytest.raises(pynvml.NVMLError_Unknown):
        tuning_utils.get_device_memory()
    bench_logger.warning.assert_not_called()
    assert calls == ["init", "shutdown"]


@pytest.mark.parametrize(
    ("cgroup_value", "expected_gib"),
    [
        ("34359738368\n", 32.0),  # cgroup v2 limit below system memory
        ("max\n", 128.0),  # cgroup v2 without a limit
        ("9223372036854771712\n", 128.0),  # cgroup v1 "unlimited" sentinel
    ],
)
def test_get_device_memory_fallback_respects_cgroup_limit(
    monkeypatch, tmp_path, cgroup_value, expected_gib
):
    """Inside a container, the fallback must not report more than the container may use."""
    _patch_nvml(monkeypatch, _raise_nvml(pynvml.NVML_ERROR_NOT_SUPPORTED))
    limit_file = tmp_path / "memory.max"
    limit_file.write_text(cgroup_value)
    monkeypatch.setattr(
        tuning_utils, "_CGROUP_MEMORY_LIMIT_FILES", (str(tmp_path / "missing"), str(limit_file))
    )
    with mock.patch("psutil.virtual_memory", return_value=SimpleNamespace(total=128 * 1024**3)):
        assert tuning_utils.get_device_memory() == pytest.approx(expected_gib)


def _nemotron_nano_12b_v2_bench_config(mamba_ssm_cache_dtype, dtype):
    """trtllm-bench model config with the NVIDIA-Nemotron-Nano-12B-v2 geometry."""
    # Pydantic accepts ssm_state_size and conv_kernel as validation aliases.
    # pyrefly: ignore [missing-argument]
    return NemotronHybridConfig(
        name="nvidia/NVIDIA-Nemotron-Nano-12B-v2",
        model_type="nemotron_h",
        param_count=12_310_001_152,
        hybrid_override_pattern="M-M-M-M*-M-M-M-M*-M-M-M-M*-M-M-M-M*-M-M-M-M*-M-M-M-M*-M-M-M-M-",
        num_hidden_layers=62,
        num_attention_heads=40,
        num_key_value_heads=8,
        hidden_size=5120,
        head_dim=128,
        ssm_state_size=128,
        conv_kernel=4,
        mamba_num_heads=128,
        mamba_head_dim=80,
        n_groups=8,
        dtype=dtype,
        mamba_ssm_cache_dtype=mamba_ssm_cache_dtype,
    )


def test_calc_engine_setting_sizes_unset_ssm_cache_dtype_from_model_dtype(monkeypatch):
    """An unset mamba_ssm_cache_dtype is sized like the model dtype."""
    monkeypatch.setattr(heuristics, "get_device_memory", lambda: 80.0)

    def engine_setting(mamba_ssm_cache_dtype, dtype):
        return heuristics.calc_engine_setting(
            _nemotron_nano_12b_v2_bench_config(mamba_ssm_cache_dtype, dtype),
            QuantConfig(),
            tp_size=1,
            pp_size=1,
            target_input_len=128,
            target_output_len=128,
        )

    bf16_setting = engine_setting("bfloat16", "bfloat16")
    fp32_setting = engine_setting("float32", "float32")
    assert fp32_setting[0] < bf16_setting[0]
    for unset in (None, "auto"):
        assert engine_setting(unset, "bfloat16") == bf16_setting
        assert engine_setting(unset, "float32") == fp32_setting


def _llm_api_options(tmp_path, **llm_args):
    options = tmp_path / "extra_llm_api_options.yaml"
    options.write_text("".join(f"{k}: {v}\n" for k, v in llm_args.items()))
    return str(options)


@pytest.mark.parametrize(
    "checkpoint_format, model_path, downloads",
    [("mistral", None, True), ("mistral", "local", False), ("HF", None, False)],
)
def test_cli_options_download_a_mistral_native_model_name_before_reading_it(
    tmp_path, checkpoint_format, model_path, downloads
):
    """A model name in a Mistral-native format is read from its snapshot, as the LLM API reads it.

    The checkpoint path is set before the model type, the tuning heuristic or the report read
    the checkpoint; a local checkpoint and the Hugging Face format are not downloaded.
    """
    snapshot = tmp_path / "snapshot"
    local = tmp_path / "local"
    env = BenchmarkEnvironment(
        model="org/model",
        checkpoint_path=local if model_path else None,
        workspace=tmp_path,
        revision="rev",
    )
    params = {}
    if checkpoint_format is not None:
        params["extra_llm_api_options"] = _llm_api_options(
            tmp_path, checkpoint_format=checkpoint_format
        )
    with mock.patch(
        "tensorrt_llm.bench.benchmark.download_hf_model", return_value=snapshot
    ) as download:
        options = get_general_cli_options(params, env)
    if downloads:
        download.assert_called_once_with("org/model", "rev")
        expected = snapshot
    else:
        download.assert_not_called()
        expected = local if model_path else None
    assert env.checkpoint_path == expected
    assert options.model_path == expected
    assert options.checkpoint_path == (expected or "org/model")


# A small dense Mistral-native model: 2 layers, 4 query and 2 KV heads of 64.
_MISTRAL_NATIVE_PARAMS = {
    "dim": 256,
    "n_layers": 2,
    "head_dim": 64,
    "hidden_dim": 512,
    "n_heads": 4,
    "n_kv_heads": 2,
    "norm_eps": 1e-5,
    "vocab_size": 1024,
    "rope_theta": 1e6,
}
# The Hugging Face config.json of another model, to tell which of the two files was read.
_HF_CONFIG = {
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_hidden_layers": 3,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "vocab_size": 1024,
    "torch_dtype": "bfloat16",
}


def _weights(*shapes):
    return {f"w{i}": torch.zeros(shape, dtype=torch.bfloat16) for i, shape in enumerate(shapes)}


def _mistral_native_checkpoint(path, *, weights="consolidated", hf_config=False):
    """Write params.json and, by `weights`, its weights.

    `weights` is "consolidated", "sharded" (consolidated shards and their index),
    "unindexed_shards" or None.
    """
    path.mkdir()
    (path / "params.json").write_text(json.dumps(_MISTRAL_NATIVE_PARAMS))
    if weights == "consolidated":
        save_file(_weights((1024, 256), (256,)), path / "consolidated.safetensors")
    elif weights in ("sharded", "unindexed_shards"):
        weight_map = {}
        for shard, (name, tensor) in enumerate(_weights((1024, 256), (256,)).items(), 1):
            file_name = f"consolidated-{shard:05d}-of-00002.safetensors"
            save_file({name: tensor}, path / file_name)
            weight_map[name] = file_name
        if weights == "sharded":
            (path / "consolidated.safetensors.index.json").write_text(
                json.dumps({"weight_map": weight_map})
            )
    if hf_config:
        (path / "config.json").write_text(json.dumps(_HF_CONFIG))
        save_file(_weights((1024, 128)), path / "model.safetensors")
    return path


@pytest.mark.parametrize(
    "checkpoint_format,model_type", [(None, "llama"), ("mistral_large_3", "mistral_common")]
)
def test_cli_options_read_the_model_type_of_the_checkpoint_format(
    tmp_path, checkpoint_format, model_type
):
    """A Mistral-native checkpoint's model type comes from params.json, even beside a config.json.

    The model type selects the multimodal prompt rendering.
    """
    checkpoint = _mistral_native_checkpoint(tmp_path / "checkpoint", hf_config=True)
    env = BenchmarkEnvironment(model="m", checkpoint_path=checkpoint, workspace=tmp_path)
    params = {}
    if checkpoint_format is not None:
        params["extra_llm_api_options"] = _llm_api_options(
            tmp_path, checkpoint_format=checkpoint_format
        )
    options = get_general_cli_options(params, env)
    assert options.checkpoint_format == checkpoint_format
    assert options.model_type == model_type


def _tune(tmp_path, checkpoint, checkpoint_format="mistral"):
    """Run get_settings without explicit limits; return the engine-setting arguments."""
    params = {
        "tp": 1,
        "pp": 1,
        "ep": 1,
        "extra_llm_api_options": _llm_api_options(
            tmp_path, checkpoint_format=checkpoint_format, enable_chunked_prefill="false"
        ),
    }
    metadata = SimpleNamespace(max_isl=4096, avg_isl=1024, avg_osl=256)
    with mock.patch(
        "tensorrt_llm.bench.benchmark.utils.general.get_benchmark_engine_settings",
        return_value=(16, 32768),
    ) as engine_settings:
        settings = get_settings(params, metadata, "mistral-native", checkpoint)
    assert settings["settings_config"]["max_batch_size"] == 16
    assert settings["settings_config"]["max_num_tokens"] == 32768
    model_config, quant_config = engine_settings.call_args.args[:2]
    return model_config, quant_config


@pytest.mark.parametrize(
    "weights,hf_config,checkpoint_format",
    [
        ("consolidated", False, "mistral"),
        ("sharded", False, "mistral"),
        ("unindexed_shards", False, "mistral"),
        # params.json wins over a config.json beside it.
        ("consolidated", True, "mistral_large_3"),
    ],
)
def test_tuning_reads_a_mistral_native_checkpoint_from_its_native_files(
    tmp_path, weights, hf_config, checkpoint_format
):
    """The tuning heuristic reads params.json and the consolidated weights, as the runtime does."""
    checkpoint = _mistral_native_checkpoint(
        tmp_path / "checkpoint", weights=weights, hf_config=hf_config
    )
    model_config, quant_config = _tune(tmp_path, checkpoint, checkpoint_format)
    assert model_config.model_type == "mistral_common"
    assert model_config.num_hidden_layers == 2
    assert model_config.num_attention_heads == 4
    assert model_config.num_key_value_heads == 2
    assert model_config.head_size == 64
    assert model_config.dtype == "bfloat16"
    assert not model_config.is_mla()
    assert model_config.param_count == 1024 * 256 + 256
    assert model_config.checkpoint_size_in_gb == (1024 * 256 + 256) * 2 / 1024**3
    assert quant_config.quant_algo is None


def test_an_image_dataset_of_a_mistral_native_checkpoint_renders_with_its_tekken_file(tmp_path):
    """An image dataset renders with the Tekken file, without --custom_tokenizer.

    trtllm-bench reads a Mistral-native checkpoint's tokenizer through mistral-common, as its
    input processor does, though the directory ships a Hugging Face tokenizer too; each image
    goes at its [IMG] marker.
    """
    import base64
    import io
    import shutil

    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from PIL import Image
    from test_common.llm_data import llm_models_root
    from test_common.mistral_tekken import TEKKEN_CHECKPOINT_FILES, write_hf_tokenizer

    from tensorrt_llm._torch.models.checkpoints.mistral.tokenizer import MistralTokenizer

    pytest.importorskip("cv2")  # mistral-common's image encoder resizes with OpenCV
    root = llm_models_root()
    tekken = None if root is None else root / TEKKEN_CHECKPOINT_FILES["v15"]
    if tekken is None or not tekken.is_file():
        pytest.skip("needs a Tekken file with an image encoder under LLM_MODELS_ROOT")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    shutil.copy(tekken, checkpoint / "tekken.json")
    write_hf_tokenizer(checkpoint)
    (checkpoint / "config.json").write_text(json.dumps({"model_type": "mistral3"}))
    image_path = tmp_path / "red.png"
    Image.new("RGB", (64, 48), (200, 30, 30)).save(image_path)

    assert not isinstance(initialize_tokenizer(str(checkpoint)), MistralTokenizer)
    tokenizer = initialize_tokenizer(str(checkpoint), checkpoint_format="mistral")
    assert isinstance(tokenizer, MistralTokenizer)
    line = {
        "task_id": 0,
        "prompt": "Describe [IMG] briefly.",
        "media_paths": [str(image_path)],
        "output_tokens": 4,
    }
    _, requests = create_dataset_from_stream(
        tokenizer,
        io.StringIO(json.dumps(line) + "\n"),
        model_dir=str(checkpoint),
        model_type="mistral_common",
        modality="image",
    )
    buffer = io.BytesIO()
    Image.open(image_path).save(buffer, "PNG")
    url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    content = [
        {"type": "text", "text": "Describe "},
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": " briefly."},
    ]
    expected = tokenizer.mistral.encode_chat_completion(
        ChatCompletionRequest.from_openai(messages=[{"role": "user", "content": content}])
    ).tokens
    assert requests[0].prompt["prompt_token_ids"] == expected


def test_tuning_reads_config_json_when_the_native_files_cannot_be_read(tmp_path):
    checkpoint = _mistral_native_checkpoint(tmp_path / "checkpoint", weights=None, hf_config=True)
    model_config, quant_config = _tune(tmp_path, checkpoint)
    assert model_config.model_type == "llama"
    assert model_config.num_hidden_layers == 3
    assert model_config.param_count == 1024 * 128
    assert quant_config.quant_algo is None


def test_tuning_of_an_unreadable_mistral_native_checkpoint_needs_explicit_limits(tmp_path):
    """Neither the native files nor a config.json describe the checkpoint."""
    checkpoint = _mistral_native_checkpoint(tmp_path / "checkpoint", weights=None)
    with pytest.raises(ValueError, match="pass --max_batch_size and --max_num_tokens"):
        _tune(tmp_path, checkpoint)


def _fp8_mistral_native_checkpoint(path, *, hf_config):
    """A Mistral-native checkpoint whose FP8 quantization only params.json declares.

    The quantization a report shows tells whether it read params.json or config.json.
    """
    checkpoint = _mistral_native_checkpoint(path, hf_config=hf_config)
    params = json.loads((checkpoint / "params.json").read_text())
    params["quantization"] = {"qformat_weight": "fp8_e4m3", "qscheme_act": "TENSOR"}
    (checkpoint / "params.json").write_text(json.dumps(params))
    return checkpoint


def _engine_report(checkpoint, checkpoint_format):
    """Return the engine section of the report for a worker loaded from `checkpoint`."""
    worker = object.__new__(BaseWorker)
    worker.doing_shutdown = True
    worker.engine = SimpleNamespace(
        model_engine=SimpleNamespace(
            model=SimpleNamespace(
                model_config=load_runtime_model_config(checkpoint, checkpoint_format)
            )
        )
    )
    keeper = StatsKeeper()
    keeper.register_request_perf_item(_perf_item(0, num_out=4, decoding_iteration=3))
    stats = PercentileStats.from_iterable([8])
    metadata = DatasetMetadata(
        isl_stats=stats, osl_stats=stats, seq_len_stats=stats, num_requests=1
    )
    runtime_config = _benchmark_runtime_config("pytorch").model_copy(
        update={
            "model": "mistral-native",
            "model_path": checkpoint,
            "mapping": {"pp_size": 1, "tp_size": 1, "moe_ep_size": 1, "world_size": 1},
        }
    )
    llm_args = {"kv_cache_config": {"dtype": "auto"}, "checkpoint_format": checkpoint_format}
    report = ReportUtility(
        keeper,
        metadata,
        runtime_config,
        mock.Mock(),
        llm_args,
        engine_config=worker.get_engine_config(),
    )
    with mock.patch.object(ReportUtility, "_query_gpu_info", return_value=None):
        return report.get_statistics_dict()["engine"]


@pytest.mark.parametrize(
    "hf_config,checkpoint_format", [(False, "mistral"), (True, "mistral_large_3")]
)
def test_report_reads_a_mistral_native_checkpoint_from_its_native_files(
    tmp_path, hf_config, checkpoint_format
):
    """The report reads the checkpoint in the format the LLM loaded, here params.json."""
    checkpoint = _fp8_mistral_native_checkpoint(tmp_path / "checkpoint", hf_config=hf_config)
    engine = _engine_report(checkpoint, checkpoint_format)
    assert engine["dtype"] == "bfloat16"
    assert engine["quantization"] == QuantAlgo.FP8_BLOCK_SCALES
    assert engine["kv_cache_dtype"] is None


def test_report_reads_config_json_in_the_hugging_face_format(tmp_path):
    checkpoint = _fp8_mistral_native_checkpoint(tmp_path / "checkpoint", hf_config=True)
    engine = _engine_report(checkpoint, None)
    assert engine["dtype"] == "bfloat16"
    assert engine["quantization"] is None


_QWEN3_5_CONFIG = SimpleNamespace(
    model_type="qwen3_5_moe",
    architectures=["Qwen3_5MoeForCausalLM"],
    max_position_embeddings=262144,
)
# Released Qwen3.5 checkpoints load as this composite config; the model class declares the hybrid
# cache manager.
_QWEN3_5_VL_CONFIG = SimpleNamespace(
    model_type="qwen3_5_moe",
    architectures=["Qwen3_5MoeForConditionalGeneration"],
    text_config=SimpleNamespace(architectures=["Qwen3_5MoeForCausalLM"]),
)
# A Modeling V2 family with no built-in class to declare its manager: the Modeling V2 routing
# registry declares it.
_KIMI_K31_CONFIG = SimpleNamespace(
    model_type="kimi_k31",
    architectures=["KimiK31ForConditionalGeneration"],
    text_config=SimpleNamespace(model_type="kimi_linear", linear_attn_config={"kda_layers": [1]}),
)
_LLAMA_CONFIG = SimpleNamespace(model_type="llama", architectures=["LlamaForCausalLM"])


def _kv_cache_config(
    tmp_path: Path,
    pretrained_config: SimpleNamespace,
    yaml_text: str | None = None,
    metadata: SimpleNamespace | None = None,
    **params: object,
) -> dict:
    """Run get_settings with explicit limits; return its kv_cache_config."""
    params = {
        "tp": 1,
        "pp": 1,
        "ep": 1,
        "max_batch_size": 8,
        "max_num_tokens": 2048,
        "modality": None,
        **params,
    }
    if yaml_text is not None:
        options = tmp_path / "extra_llm_api_options.yaml"
        options.write_text(yaml_text)
        params["extra_llm_api_options"] = str(options)
    if metadata is None:
        metadata = SimpleNamespace(
            max_isl=300, avg_isl=256, avg_osl=200, avg_sequence_length=456, max_sequence_length=600
        )
    with mock.patch(
        "tensorrt_llm.bench.benchmark.utils.general.load_pretrained_config",
        return_value=pretrained_config,
    ):
        settings = get_settings(params, metadata, "org/model", None)
    return settings["performance_options"]["pytorch_config"]["kv_cache_config"]


@pytest.mark.parametrize(
    "pretrained_config",
    [_QWEN3_5_CONFIG, _QWEN3_5_VL_CONFIG, _KIMI_K31_CONFIG],
    ids=["qwen3_5_text", "qwen3_5_composite", "kimi_k31_composite"],
)
def test_hybrid_model_defaults_avg_seq_len_to_dataset_sequence_length(
    tmp_path: Path, pretrained_config: SimpleNamespace
) -> None:
    assert _kv_cache_config(tmp_path, pretrained_config)["avg_seq_len"] == 456


def test_hybrid_model_counts_every_turn_of_a_multi_turn_dataset(tmp_path: Path) -> None:
    metadata = SimpleNamespace(
        max_isl=300, avg_isl=200, avg_osl=512, avg_sequence_length=2248, max_sequence_length=2500
    )
    kv_cache_config = _kv_cache_config(tmp_path, _QWEN3_5_CONFIG, metadata=metadata)
    assert kv_cache_config["avg_seq_len"] == 2248


def test_multimodal_dataset_leaves_avg_seq_len_unset(tmp_path: Path) -> None:
    kv_cache_config = _kv_cache_config(tmp_path, _QWEN3_5_CONFIG, modality="image")
    assert "avg_seq_len" not in kv_cache_config


def test_non_hybrid_model_leaves_avg_seq_len_unset(tmp_path: Path) -> None:
    assert "avg_seq_len" not in _kv_cache_config(tmp_path, _LLAMA_CONFIG)


@pytest.mark.parametrize(
    "yaml_text,expected",
    [
        ("kv_cache_config:\n  avg_seq_len: 1024\n", 1024),
        ("kv_cache_config:\n  avg_seq_len: null\n", None),
    ],
)
def test_hybrid_model_keeps_avg_seq_len_from_yaml(
    tmp_path: Path, yaml_text: str, expected: int | None
) -> None:
    kv_cache_config = _kv_cache_config(tmp_path, _QWEN3_5_CONFIG, yaml_text)
    assert kv_cache_config["avg_seq_len"] == expected


def test_mistral_native_checkpoint_leaves_avg_seq_len_unset(tmp_path: Path) -> None:
    kv_cache_config = _kv_cache_config(tmp_path, _QWEN3_5_CONFIG, "checkpoint_format: mistral\n")
    assert "avg_seq_len" not in kv_cache_config


def test_model_kwargs_leave_avg_seq_len_unset(tmp_path: Path) -> None:
    kv_cache_config = _kv_cache_config(
        tmp_path, _QWEN3_5_CONFIG, "model_kwargs:\n  max_position_embeddings: 400\n"
    )
    assert "avg_seq_len" not in kv_cache_config


def _settings_reading_config(tmp_path: Path, yaml_text: str | None, load_config: mock.Mock) -> dict:
    """Run get_settings with load_config as the model config reader."""
    params = {"tp": 1, "pp": 1, "ep": 1, "max_batch_size": 8, "max_num_tokens": 2048}
    params["modality"] = None
    if yaml_text is not None:
        options = tmp_path / "extra_llm_api_options.yaml"
        options.write_text(yaml_text)
        params["extra_llm_api_options"] = str(options)
    metadata = SimpleNamespace(
        max_isl=300, avg_isl=256, avg_osl=200, avg_sequence_length=456, max_sequence_length=600
    )
    with mock.patch(
        "tensorrt_llm.bench.benchmark.utils.general.load_pretrained_config", load_config
    ):
        settings = get_settings(params, metadata, "org/model", None)
    return settings["performance_options"]["pytorch_config"]["kv_cache_config"]


@pytest.mark.parametrize(
    "yaml_text,expected_revision,expected_trust",
    [
        (None, None, True),
        ("revision: abc123\n", "abc123", True),
        ("hf_revision: abc123\n", "abc123", True),
        ("trust_remote_code: false\n", None, False),
    ],
    ids=["default", "revision", "hf_revision", "untrusted"],
)
def test_avg_seq_len_reads_the_config_as_the_llm_loads_it(
    tmp_path: Path,
    yaml_text: str | None,
    expected_revision: str | None,
    expected_trust: bool,
) -> None:
    load_config = mock.Mock(return_value=_QWEN3_5_CONFIG)
    _settings_reading_config(tmp_path, yaml_text, load_config)
    load_config.assert_called_once_with(
        "org/model", trust_remote_code=expected_trust, revision=expected_revision
    )


def test_untrusted_remote_code_config_leaves_avg_seq_len_unset(tmp_path: Path) -> None:
    load_config = mock.Mock(side_effect=ValueError("requires trust_remote_code=True"))
    kv_cache_config = _settings_reading_config(tmp_path, "trust_remote_code: false\n", load_config)
    assert "avg_seq_len" not in kv_cache_config


def test_trusted_config_read_failure_propagates(tmp_path: Path) -> None:
    load_config = mock.Mock(side_effect=ValueError("malformed config"))
    with pytest.raises(ValueError, match="malformed config"):
        _settings_reading_config(tmp_path, None, load_config)


def test_auto_config_fallback_reads_the_pinned_revision(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))
    with mock.patch(
        "transformers.AutoConfig.from_pretrained",
        return_value=SimpleNamespace(model_type="llama"),
    ) as from_pretrained:
        load_pretrained_config(str(tmp_path), trust_remote_code=False, revision="abc123")
    from_pretrained.assert_called_once_with(
        str(tmp_path), trust_remote_code=False, revision="abc123"
    )


def test_hybrid_model_with_pool_ratio_leaves_avg_seq_len_unset(tmp_path: Path) -> None:
    kv_cache_config = _kv_cache_config(
        tmp_path, _QWEN3_5_CONFIG, "kv_cache_config:\n  pool_ratio: [1.0]\n"
    )
    assert "avg_seq_len" not in kv_cache_config
    assert kv_cache_config["pool_ratio"] == [1.0]


@pytest.mark.parametrize(
    "yaml_text,params,expected",
    [
        (None, {"max_seq_len": 400}, 400),
        ("max_seq_len: 300\n", {}, 300),
        # The CLI value takes precedence over the YAML value.
        ("max_seq_len: 300\n", {"max_seq_len": 350}, 350),
        ("max_seq_len: 300\n", {"max_seq_len": 4096}, 456),
        (None, {"max_seq_len": 4096}, 456),
        # A CLI value of zero is unset, so the YAML value or the dataset applies.
        (None, {"max_seq_len": 0}, 456),
        ("max_seq_len: 300\n", {"max_seq_len": 0}, 300),
    ],
)
def test_hybrid_model_caps_avg_seq_len_at_max_seq_len(
    tmp_path: Path, yaml_text: str | None, params: dict, expected: int
) -> None:
    kv_cache_config = _kv_cache_config(tmp_path, _QWEN3_5_CONFIG, yaml_text, **params)
    assert kv_cache_config["avg_seq_len"] == expected


@pytest.mark.parametrize(
    "pretrained_config",
    [
        SimpleNamespace(**{**vars(_QWEN3_5_CONFIG), "max_position_embeddings": 400}),
        SimpleNamespace(
            **{
                **vars(_QWEN3_5_VL_CONFIG),
                "text_config": SimpleNamespace(
                    architectures=["Qwen3_5MoeForCausalLM"], max_position_embeddings=400
                ),
            }
        ),
    ],
    ids=["top_level", "text_config"],
)
def test_hybrid_model_caps_avg_seq_len_at_model_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pretrained_config: SimpleNamespace
) -> None:
    monkeypatch.delenv("TLLM_ALLOW_LONG_MAX_MODEL_LEN", raising=False)
    assert _kv_cache_config(tmp_path, pretrained_config)["avg_seq_len"] == 400


def test_allow_long_max_model_len_skips_the_model_context_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
    pretrained_config = SimpleNamespace(**{**vars(_QWEN3_5_CONFIG), "max_position_embeddings": 400})
    assert _kv_cache_config(tmp_path, pretrained_config)["avg_seq_len"] == 456


def test_allow_long_max_model_len_keeps_the_context_cap_without_a_max_seq_len(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # With max_seq_len null in the YAML, the runtime uses the model's context length even when
    # TLLM_ALLOW_LONG_MAX_MODEL_LEN is set.
    monkeypatch.setenv("TLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
    pretrained_config = SimpleNamespace(**{**vars(_QWEN3_5_CONFIG), "max_position_embeddings": 400})
    kv_cache_config = _kv_cache_config(tmp_path, pretrained_config, "max_seq_len: null\n")
    assert kv_cache_config["avg_seq_len"] == 400


@pytest.mark.parametrize(
    "process_value,override_value,expected",
    [
        (None, "1", 456),
        ("1", "0", 400),
    ],
    ids=["override_allows", "override_disallows"],
)
def test_env_overrides_decide_the_model_context_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_value: str | None,
    override_value: str,
    expected: int,
) -> None:
    # The runtime applies the YAML's env_overrides before it clamps max_seq_len.
    if process_value is None:
        monkeypatch.delenv("TLLM_ALLOW_LONG_MAX_MODEL_LEN", raising=False)
    else:
        monkeypatch.setenv("TLLM_ALLOW_LONG_MAX_MODEL_LEN", process_value)
    pretrained_config = SimpleNamespace(**{**vars(_QWEN3_5_CONFIG), "max_position_embeddings": 400})
    yaml_text = f"env_overrides:\n  TLLM_ALLOW_LONG_MAX_MODEL_LEN: '{override_value}'\n"
    kv_cache_config = _kv_cache_config(tmp_path, pretrained_config, yaml_text, max_seq_len=4096)
    assert kv_cache_config["avg_seq_len"] == expected


_RELEASE_ENV = "TRTLLM_RELEASE_CHECKPOINT_PAGE_CACHE"


@pytest.fixture
def llm_kwargs(monkeypatch: pytest.MonkeyPatch) -> Callable[..., dict]:
    """``get_llm``, returning the LLM's keyword arguments instead of an LLM."""
    monkeypatch.delenv(_RELEASE_ENV, raising=False)
    monkeypatch.setattr(benchmark_module, "PyTorchLLM", lambda **kwargs: kwargs)
    runtime_config = SimpleNamespace(iteration_log=None, backend="pytorch")

    def get_llm_kwargs(**kwargs: object) -> dict:
        return benchmark_module.get_llm(runtime_config, {"model": "org/model", **kwargs})

    return get_llm_kwargs


def test_get_llm_releases_the_checkpoint_page_cache(llm_kwargs: Callable[..., dict]) -> None:
    assert llm_kwargs()["env_overrides"] == {_RELEASE_ENV: "1"}
    assert llm_kwargs(env_overrides={"OTHER": "x"})["env_overrides"] == {
        "OTHER": "x",
        _RELEASE_ENV: "1",
    }


def test_get_llm_keeps_an_explicit_page_cache_setting(
    monkeypatch: pytest.MonkeyPatch, llm_kwargs: Callable[..., dict]
) -> None:
    assert llm_kwargs(env_overrides={_RELEASE_ENV: "0"})["env_overrides"] == {_RELEASE_ENV: "0"}

    monkeypatch.setenv(_RELEASE_ENV, "0")
    assert "env_overrides" not in llm_kwargs()

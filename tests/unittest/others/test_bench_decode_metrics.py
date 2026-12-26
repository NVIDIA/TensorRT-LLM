# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest

from tensorrt_llm.bench.dataclasses.configuration import RuntimeConfig
from tensorrt_llm.bench.dataclasses.general import DatasetMetadata
from tensorrt_llm.bench.dataclasses.reporting import PerfItemTuple, ReportUtility, StatsKeeper
from tensorrt_llm.bench.dataclasses.statistics import PercentileStats, RequestRecord

__extra_import_path__ = ["~/tests/integration"]
pytestmark = pytest.mark.cpu_only


def _record(request_id: int, output_tokens: int, first_token_ns: int | None) -> PerfItemTuple:
    return PerfItemTuple(
        start_timestamp=0,
        end_timestamp=1_000_000_000,
        request_id=request_id,
        num_input_tokens=8,
        response_is_final=True,
        error=False,
        tokens=list(range(output_tokens)),
        decoding_iteration=max(0, output_tokens - 1),
        time_on_first_token=first_token_ns,
    )


@pytest.mark.parametrize(
    ("output_tokens", "first_token_ns"),
    [(0, None), (1, 100_000_000), (4, None), (4, 1_000_000_000)],
    ids=["empty-output", "one-token", "missing-first-token-time", "zero-decode-time"],
)
def test_decode_metrics_exclude_unmeasurable_requests(
    output_tokens: int, first_token_ns: int | None
) -> None:
    keeper = StatsKeeper()
    keeper.register_request_perf_item(_record(0, 4, 100_000_000))
    keeper.register_request_perf_item(_record(1, output_tokens, first_token_ns))

    stats = keeper.generate_statistics_summary(max_draft_tokens=0, batch_size=1)

    assert stats.tpot_percentiles == PercentileStats.from_iterable([300_000_000])
    assert stats.generation_tp_percentiles == PercentileStats.from_iterable([1 / 300_000_000])
    assert keeper.requests[1].intertoken_latency is None
    assert keeper.requests[1].generation_token_throughput is None
    assert stats.num_requests == 2
    assert stats.total_output_tokens == 4 + output_tokens


@pytest.mark.parametrize(
    ("first_token_ns", "expected_tpot_ns", "expected_generation_throughput"),
    [(99, None, None), (100, 300.0, 3 / 900)],
    ids=["before-start", "at-start"],
)
def test_decode_metrics_respect_first_token_lower_bound(
    first_token_ns: int,
    expected_tpot_ns: float | None,
    expected_generation_throughput: float | None,
) -> None:
    request = RequestRecord(
        start_timestamp=100,
        end_timestamp=1000,
        first_token_timestamp=first_token_ns,
        tokens=[0, 1, 2, 3],
    )

    assert request.intertoken_latency == expected_tpot_ns
    assert request.generation_token_throughput == expected_generation_throughput


@pytest.fixture
def report_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[DatasetMetadata, RuntimeConfig]:
    lengths = PercentileStats.from_iterable([8])
    monkeypatch.setattr(ReportUtility, "_query_gpu_info", lambda self: None)
    return (
        DatasetMetadata(
            isl_stats=lengths, osl_stats=lengths, seq_len_stats=lengths, num_requests=1
        ),
        RuntimeConfig(
            model="test-model",
            sw_version="test",
            settings_config={"max_batch_size": 1, "max_num_tokens": 128},
            mapping={"tp_size": 1, "pp_size": 1, "moe_ep_size": 1, "world_size": 1},
            performance_options={"pytorch_config": {}},
            backend="pytorch",
        ),
    )


@pytest.mark.parametrize("output_tokens", [1, 4], ids=["no-samples", "measured-sample"])
def test_decode_metrics_in_json_and_terminal(
    output_tokens: int, report_settings: tuple[DatasetMetadata, RuntimeConfig]
) -> None:
    keeper = StatsKeeper()
    keeper.register_request_perf_item(_record(0, output_tokens, 100_000_000))
    report_logger = Mock()
    report = ReportUtility(keeper, *report_settings, report_logger, {}, streaming=True)
    tokenizer = Mock()
    tokenizer.decode.return_value = "response"

    (request,) = json.loads(json.dumps(report.get_request_info(tokenizer)))
    assert request["output"] == "response"
    assert request["output_tokens"] == output_tokens
    assert "tokens" not in request
    assert request["end_to_end_latency"] == 1_000_000_000
    assert request["time_to_first_token"] == 100_000_000
    tokenizer.decode.assert_called_once_with(list(range(output_tokens)))

    metrics = json.loads(json.dumps(report.get_statistics_dict()["streaming_metrics"]))
    assert metrics["avg_ttft_ms"] == pytest.approx(100)
    if output_tokens == 1:
        assert request["intertoken_latency"] is None
        assert request["generation_token_throughput"] is None
        assert metrics["avg_tpot_ms"] is None
        assert metrics["token_output_speed_tok_s"] is None
        assert metrics["tpot_percentiles"] is None
        assert metrics["gen_tps_percentiles"] is None
        expected_tpot, expected_speed = "N/A", "N/A"
    else:
        assert request["intertoken_latency"] == pytest.approx(300_000_000)
        assert request["generation_token_throughput"] == pytest.approx(
            1 / 300_000_000, rel=1e-6, abs=0
        )
        assert metrics["avg_tpot_ms"] == pytest.approx(300)
        assert metrics["token_output_speed_tok_s"] == pytest.approx(10 / 3)
        assert metrics["tpot_percentiles"]["p99"] == pytest.approx(300)
        assert metrics["gen_tps_percentiles"]["p99"] == pytest.approx(10 / 3)
        expected_tpot, expected_speed = "300.0000", "3.3333"

    report.report_statistics()
    terminal = report_logger.info.call_args.args[0]
    assert terminal.split("Average time-per-output-token [TPOT] (ms):", 1)[1].split()[0] == (
        expected_tpot
    )
    assert terminal.split("Per User Output Speed (tps/user):", 1)[1].split()[0] == expected_speed
    if output_tokens == 1:
        assert "[TPOT] N/A" in terminal
        assert "[GTPS] N/A" in terminal


def test_default_non_streaming_report_serializes_unavailable_decode_metrics(
    report_settings: tuple[DatasetMetadata, RuntimeConfig],
) -> None:
    keeper = StatsKeeper()
    keeper.register_request_perf_item(_record(0, 4, None))
    report_logger = Mock()
    report = ReportUtility(keeper, *report_settings, report_logger, {})
    tokenizer = Mock()
    tokenizer.decode.return_value = "response"

    (request,) = json.loads(json.dumps(report.get_request_info(tokenizer)))
    assert request["intertoken_latency"] is None
    assert request["generation_token_throughput"] is None
    assert request["output_tokens"] == 4
    assert request["end_to_end_latency"] == 1_000_000_000

    summary = json.loads(json.dumps(report.get_statistics_dict()))
    assert "streaming_metrics" not in summary
    assert summary["request_info"]["num_requests"] == 1
    assert summary["performance"]["request_throughput_req_s"] == pytest.approx(1)
    assert summary["performance"]["system_output_throughput_tok_s"] == pytest.approx(4)
    assert summary["performance"]["avg_request_latency_ms"] == pytest.approx(1000)

    report.report_statistics()
    assert "[TPOT]" not in report_logger.info.call_args.args[0]


@pytest.mark.parametrize(
    ("value", "expected_token"),
    [
        ("N/A \t", "N/A"),
        ("0.0000", "0.0000"),
        ("300.0000", "300.0000"),
        (None, None),
        ("N/A (unavailable)", None),
    ],
    ids=["unavailable", "zero", "measured", "missing", "invalid-unavailable"],
)
def test_offline_perf_reader_handles_tpot(value: str | None, expected_token: str | None) -> None:
    from defs.perf import test_perf

    metric_type = test_perf.PerfMetricType.OUTPUT_TOKEN_TIME
    metric_regex = test_perf.BENCH_PERF_METRIC_LOG_QUERIES[metric_type]
    reader = cast(
        test_perf.MultiMetricPerfTest,
        SimpleNamespace(
            _config=SimpleNamespace(num_gpus=1, runtime="bench"),
            _current_metric=SimpleNamespace(
                cmd_idx=1,
                metric_name="mean_tpot",
                metric_type=metric_type,
                metric_regex=metric_regex,
            ),
        ),
    )
    tpot_line = (
        f"Average time-per-output-token [TPOT] (ms):        {value}\r\n"
        if value is not None
        else ""
    )
    log = (
        "Average time-to-first-token [TTFT] (ms):          100.0000\r\n"
        f"{tpot_line}"
        "Per User Output Speed (tps/user):                 N/A\r\n"
    )
    match = metric_regex.search(log)
    if expected_token is None:
        with pytest.raises(RuntimeError, match="Cannot find perf result for mean_tpot"):
            test_perf.MultiMetricPerfTest.get_perf_result(reader, {1: log})
        assert match is None
    else:
        expected = None if expected_token == "N/A" else float(expected_token)
        assert test_perf.MultiMetricPerfTest.get_perf_result(reader, {1: log}) == expected
        assert match is not None
        assert match[1] == expected_token

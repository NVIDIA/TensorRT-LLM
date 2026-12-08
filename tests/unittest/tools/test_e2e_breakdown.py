# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The cases, engine settings and report of ``tensorrt_llm/tools/e2e_breakdown``."""

import json

import pytest
import yaml

from tensorrt_llm.tools.e2e_breakdown import report
from tensorrt_llm.tools.e2e_breakdown.cases import (
    BreakdownCase,
    engine_llm_args,
    load_cases,
    parse_cases,
)

pytestmark = pytest.mark.cpu_only

_CASES = [
    {"name": "decode_b1_kv8k", "batch_size": 1, "input_len": 1, "kv_len": 8192},
    {"name": "decode_b8_kv8k", "batch_size": 8, "input_len": 1, "kv_len": 8192},
    {"name": "prefill_b1_8k", "batch_size": 1, "input_len": 8192},
    {"name": "prefill_b1_4k_on_4k", "batch_size": 1, "input_len": 4096, "kv_len": 4096},
]

# A serving configuration as trtllm-serve --config reads it.
_SERVING = {
    "max_batch_size": 64,
    "max_num_tokens": 16384,
    "max_seq_len": 16384,
    "cuda_graph_config": {"enable_padding": True, "max_batch_size": 64},
    "kv_cache_config": {"free_gpu_memory_fraction": 0.5},
}


def test_parse_cases():
    cases = parse_cases(
        _CASES + [{**_CASES[0], "name": "decode_b1_kv0", "kv_len": 0, "iterations": 3}]
    )
    assert cases[0] == BreakdownCase("decode_b1_kv8k", 1, 1, 8192)
    assert cases[2] == BreakdownCase("prefill_b1_8k", 1, 8192, 0, None)
    assert cases[4] == BreakdownCase("decode_b1_kv0", 1, 1, 0, 3)
    decode, _, prefill, chunk, _ = cases
    assert (decode.is_decode, decode.phase) == (True, "decode")
    assert (chunk.is_decode, chunk.phase) == (False, "prefill")
    # A decode step runs every token of a speculative step, a prefill chunk its new tokens.
    assert cases[1].num_tokens(5) == 40
    assert prefill.num_tokens(5) == 8192
    # The step's tokens and the next step's draft tokens come on top of the cached ones.
    assert decode.seq_len(5) == 8192 + 1 + 5
    assert chunk.seq_len(5) == 8192 + 5


@pytest.mark.parametrize(
    "entries, message",
    [
        ([], "non-empty list"),
        ({"name": "a", "batch_size": 1, "input_len": 1}, "non-empty list"),
        ("decode", "non-empty list"),
        ([1], "a mapping, not int"),
        ([{"name": "a", "batch_size": 1, "input_len": 1, "osl": 8}], r"unknown fields \['osl'\]"),
        ([{"name": "a", "batch_size": 1}], r"missing \['input_len'\]"),
        ([{"name": "a b", "batch_size": 1, "input_len": 1}], "must match"),
        ([{"name": 7, "batch_size": 1, "input_len": 1}], "must match"),
        ([{"name": "a", "batch_size": 0, "input_len": 1}], "batch_size must be an integer >= 1"),
        ([{"name": "a", "batch_size": 1.0, "input_len": 1}], "batch_size must be an integer"),
        ([{"name": "a", "batch_size": True, "input_len": 1}], "batch_size must be an integer"),
        ([{"name": "a", "batch_size": 1, "input_len": 0}], "input_len must be an integer >= 1"),
        ([{"name": "a", "batch_size": 1, "input_len": 1, "kv_len": -1}], "kv_len must be"),
        ([{"name": "a", "batch_size": 1, "input_len": 1, "kv_len": None}], "kv_len must be"),
        ([{"name": "a", "batch_size": None, "input_len": 1}], "batch_size must be"),
        ([{"name": "a", "batch_size": 1, "input_len": 1, "iterations": 0}], "iterations must be"),
        (
            [
                {"name": "a", "batch_size": 1, "input_len": 1},
                {"name": "a", "batch_size": 2, "input_len": 1},
            ],
            r"duplicate names \['a'\]",
        ),
    ],
)
def test_parse_cases_rejects(entries, message):
    with pytest.raises(ValueError, match=message):
        parse_cases(entries)


@pytest.mark.parametrize("suffix", [".yaml", ".json"])
def test_load_cases(tmp_path, suffix):
    path = tmp_path / f"cases{suffix}"
    path.write_text(json.dumps(_CASES) if suffix == ".json" else yaml.safe_dump(_CASES))
    assert load_cases(str(path)) == parse_cases(_CASES)


def test_engine_llm_args_fit_the_cases():
    args = engine_llm_args(
        _SERVING, parse_cases(_CASES), tokens_per_decode_step=5, load_format="dummy"
    )
    assert args["load_format"] == "dummy"
    assert args["max_batch_size"] == 8
    assert args["max_num_tokens"] == 8192
    # The serving value sizes the decode graphs' attention workspaces; it fits every case.
    assert args["max_seq_len"] == 16384
    # Graphs of the decode cases' batch sizes only; the serving bound would add others.
    assert args["cuda_graph_config"] == {"enable_padding": True, "batch_sizes": [1, 8]}
    assert args["prefill_cuda_graph_backend"] == "disabled"
    assert args["kv_cache_config"] == _SERVING["kv_cache_config"]
    assert _SERVING["cuda_graph_config"] == {"enable_padding": True, "max_batch_size": 64}


def test_engine_llm_args_raise_max_seq_len_for_a_longer_case():
    cases = parse_cases(
        [{"name": "decode_b2_kv32k", "batch_size": 2, "input_len": 1, "kv_len": 32768}]
    )
    args = engine_llm_args(_SERVING, cases, tokens_per_decode_step=1, load_format="auto")
    assert args["max_seq_len"] == 32768 + 1 + 1
    assert args["max_num_tokens"] == 2
    unset = {k: v for k, v in _SERVING.items() if k != "max_seq_len"}
    assert engine_llm_args(unset, cases, tokens_per_decode_step=1, load_format="auto")[
        "max_seq_len"
    ] == (32768 + 1 + 1)


def test_engine_llm_args_without_decode_cases_capture_no_graphs():
    cases = parse_cases([_CASES[2]])
    args = engine_llm_args(_SERVING, cases, tokens_per_decode_step=5, load_format="dummy")
    assert args["cuda_graph_config"] is None
    assert args["max_batch_size"] == 1


def test_engine_llm_args_graph_settings():
    decode = parse_cases([_CASES[0]])
    no_graphs = {**_SERVING, "cuda_graph_config": None}
    with pytest.raises(ValueError, match="cuda_graph_config: null"):
        engine_llm_args(no_graphs, decode, tokens_per_decode_step=1, load_format="dummy")
    # A prefill case runs eagerly with or without graphs.
    assert (
        engine_llm_args(
            no_graphs, parse_cases([_CASES[2]]), tokens_per_decode_step=1, load_format="dummy"
        )["cuda_graph_config"]
        is None
    )
    default_graphs = {k: v for k, v in _SERVING.items() if k != "cuda_graph_config"}
    assert engine_llm_args(default_graphs, decode, tokens_per_decode_step=1, load_format="dummy")[
        "cuda_graph_config"
    ] == {"batch_sizes": [1]}


@pytest.mark.parametrize(
    "variants, captured",
    [
        (None, ["greedy"]),
        (["greedy", "advanced"], ["greedy"]),
        # Without greedy graphs, greedy batches replay the sampled ones, as in serving.
        (["advanced"], ["advanced"]),
    ],
)
def test_engine_llm_args_capture_the_greedy_graphs(variants, captured):
    decode = parse_cases([_CASES[0]])
    graphs = {"enable_padding": True}
    if variants is not None:
        graphs["sampling_variants"] = variants
    serving = {**_SERVING, "cuda_graph_config": graphs}

    def capture(greedy_graphs_only):
        return engine_llm_args(
            serving,
            decode,
            tokens_per_decode_step=5,
            load_format="dummy",
            greedy_graphs_only=greedy_graphs_only,
        )["cuda_graph_config"]

    assert capture(True) == {
        "enable_padding": True,
        "batch_sizes": [1],
        "sampling_variants": captured,
    }
    # Engines that capture no per-variant graphs keep the serving setting.
    assert capture(False) == {"batch_sizes": [1], **graphs}


def _segments(scale):
    """One forward's segments: model segments around two layers of different kinds."""
    return [
        {"name": "embed", "layer": None, "ms": [0.1 * scale, 0.3 * scale]},
        {"name": "attn", "layer": 0, "ms": [1.0 * scale, 1.0 * scale]},
        {"name": "moe", "layer": 0, "ms": [2.0 * scale, 2.0 * scale]},
        {"name": "attn", "layer": 1, "ms": [3.0 * scale, 3.0 * scale]},
        {"name": "moe", "layer": 1, "ms": [4.0 * scale, 4.0 * scale]},
        {"name": "lm_head", "layer": None, "ms": [0.5 * scale, 0.5 * scale]},
        {"name": "end", "layer": None, "ms": [0.2 * scale, 0.2 * scale]},
    ]


def _rank_result(rank, forward_ms, probed_ms, scale):
    return {
        "rank": rank,
        "tokens_per_decode_step": 5,
        "layer_kinds": {0: "kda_moe", 1: "mla-moe"},
        "cases": {
            "decode_b1_kv8k": {
                "forward_ms": forward_ms,
                "probed_forward_ms": probed_ms,
                "segments": _segments(scale),
            }
        },
    }


@pytest.fixture
def result():
    cases = parse_cases([_CASES[0]])
    ranks = [
        _rank_result(1, [11.0, 11.0], [12.5, 12.5], 2.0),
        _rank_result(0, [10.0, 12.0], [11.0, 13.0], 1.0),
    ]
    return report.aggregate(cases, ranks)


def test_aggregate(result):
    assert result["world_size"] == 2
    assert result["tokens_per_decode_step"] == 5
    case = result["cases"]["decode_b1_kv8k"]
    assert (case["phase"], case["batch_size"], case["input_len"], case["kv_len"]) == (
        "decode",
        1,
        1,
        8192,
    )
    assert case["num_tokens"] == 5
    assert case["iterations"] == 2
    # Means over the iterations of each rank, then over the ranks.
    assert case["forward_ms"] == pytest.approx(11.0)
    assert case["probed_forward_ms"] == pytest.approx(12.25)
    assert case["probe_overhead_ms"] == pytest.approx(1.25)
    assert case["ranks"] == [
        {"rank": 0, "forward_ms": 11.0, "probed_forward_ms": 12.0},
        {"rank": 1, "forward_ms": 11.0, "probed_forward_ms": 12.5},
    ]
    assert case["model_segments_ms"] == pytest.approx({"embed": 0.3, "lm_head": 0.75, "end": 0.3})
    # Each module's time over all layers.
    assert case["modules_ms"] == pytest.approx({"attn": 6.0, "moe": 9.0})
    assert case["layer_kinds"] == {
        "kda_moe": {
            "layers": 1,
            "total": pytest.approx(4.5),
            "segments_ms": pytest.approx({"attn": 1.5, "moe": 3.0}),
        },
        "mla-moe": {
            "layers": 1,
            "total": pytest.approx(10.5),
            "segments_ms": pytest.approx({"attn": 4.5, "moe": 6.0}),
        },
    }
    assert [layer["layer"] for layer in case["layers"]] == [0, 1]
    assert case["layers"][1]["kind"] == "mla-moe"


def test_aggregate_layers_without_a_kind():
    ranks = [_rank_result(0, [1.0], [1.0], 1.0)]
    ranks[0]["layer_kinds"] = {}
    case = report.aggregate(parse_cases([_CASES[0]]), ranks)["cases"]["decode_b1_kv8k"]
    assert list(case["layer_kinds"]) == [report.DEFAULT_LAYER_KIND]
    assert case["layer_kinds"][report.DEFAULT_LAYER_KIND]["layers"] == 2


def test_aggregate_rejects_ranks_that_fired_different_probes():
    ranks = [_rank_result(0, [1.0], [1.0], 1.0), _rank_result(1, [1.0], [1.0], 1.0)]
    ranks[1]["cases"]["decode_b1_kv8k"]["segments"].pop()
    with pytest.raises(RuntimeError, match="different probes"):
        report.aggregate(parse_cases([_CASES[0]]), ranks)
    with pytest.raises(ValueError, match="no rank results"):
        report.aggregate(parse_cases([_CASES[0]]), [])


def test_summary_metrics(result):
    metrics = report.summary_metrics(result["cases"]["decode_b1_kv8k"])
    assert list(metrics) == [
        "forward",
        "probed_forward",
        "probe_overhead",
        "embed",
        "lm_head",
        "end",
        "layers_attn",
        "layers_moe",
        "kda_moe",
        "kda_moe_attn",
        "kda_moe_moe",
        "mla_moe",
        "mla_moe_attn",
        "mla_moe_moe",
    ]
    assert metrics["forward"] == pytest.approx(11.0)
    assert metrics["layers_moe"] == pytest.approx(9.0)
    assert metrics["mla_moe_moe"] == pytest.approx(6.0)


def test_summary_metrics_reject_two_metrics_of_one_name(result):
    case = result["cases"]["decode_b1_kv8k"]
    with pytest.raises(ValueError, match="'forward'"):
        report.summary_metrics({**case, "model_segments_ms": {"forward": 1.0}})
    # The layer kind "kda" with the segment "moe_attn" would also be "kda_moe_attn".
    kinds = {
        **case["layer_kinds"],
        "kda": {"layers": 1, "total": 1.0, "segments_ms": {"moe_attn": 1.0}},
    }
    with pytest.raises(ValueError, match="'kda_moe_attn'"):
        report.summary_metrics({**case, "layer_kinds": kinds})


def test_metric_lines_round_trip(result):
    lines = report.metric_lines(result)
    assert lines[0] == "E2E Breakdown decode_b1_kv8k forward (ms): 11.0000"
    assert all(report.METRIC_LINE.match(line) for line in lines)
    log = "\n".join(["[TRT-LLM] [I] loading", report.format_table(result), *lines, "done"])
    parsed = report.parse_metric_lines(log)
    expected = report.summary_metrics(result["cases"]["decode_b1_kv8k"])
    assert list(parsed) == ["decode_b1_kv8k"]
    assert parsed["decode_b1_kv8k"] == pytest.approx(expected, abs=1e-4)


def test_format_table(result):
    table = report.format_table(result)
    assert table.splitlines()[0] == (
        "decode_b1_kv8k: decode, 1 requests x 1 new tokens on 8192 cached, 2 iterations x 2 ranks"
    )
    assert "after the last probe" in table
    assert "layers, by module" in table
    assert "mla-moe x1" in table
    assert report.format_table(result, case="other") == ""

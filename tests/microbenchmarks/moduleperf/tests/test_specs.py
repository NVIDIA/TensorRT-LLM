# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only contract tests for specs, candidate ids, and CSV loading."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest
from moduleperf.specs import (
    ATTENTION_CSV_COLUMNS,
    ATTENTION_IMPLS,
    ATTENTION_OPTIONAL_CSV_COLUMNS,
    MOE_CSV_COLUMNS,
    MOE_IMPLS,
    case_spec_from_attention_row,
    case_spec_from_moe_row,
    load_case_rows,
    make_candidate_id,
    make_run_spec,
    measured_token_count,
    requested_config_for_case,
    short_config_hash,
)

pytestmark = pytest.mark.cpu_only


def _row(columns, **overrides):
    row = {column: "" for column in columns}
    row.update({key: str(value) for key, value in overrides.items()})
    return row


def _moe_row(**overrides):
    defaults = {
        "case_id": "moe__unit__shape__moe__time",
        "enabled": "true",
        "priority_group": "smoke",
        "module": "moe",
        "phase": "moe",
        "impl": "v2_module",
        "model": "deepseek_v4_1_flash",
        "recipe": "deepseek_v41_moe_module",
        "world_size": "1",
        "simulated_parallel": "true",
        "num_tokens": "64",
        "routing_mode": "forced",
        "comm_pattern": "balanced_alltoall",
        "expert_pattern": "balanced",
        "routing_seed": "0",
        "parallel_mode": "CUSTOM",
        "moe_ep_size": "1",
        "moe_tp_size": "1",
        "enable_attention_dp": "false",
        "cuda_graph": "false",
        "quant": "NVFP4",
        "dtype": "bfloat16",
        "warmup": "1",
        "iters": "12",
        "search": "none",
        "isolation": "subprocess",
    }
    defaults.update(overrides)
    return _row(MOE_CSV_COLUMNS, **defaults)


def _attention_row(**overrides):
    defaults = {
        "case_id": "attention__unit__context__time",
        "enabled": "true",
        "priority_group": "smoke",
        "module": "attention",
        "impl": "v1_gqa",
        "model": "small_gqa",
        "recipe": "v1_attention",
        "world_size": "1",
        "phase": "context",
        "attention_family": "gqa",
        "batch_size": "2",
        "seq_len": "8",
        "num_cached_tokens": "0",
        "predicted_tokens_per_seq": "1",
        "num_contexts": "2",
        "num_heads": "24",
        "num_kv_heads": "2",
        "head_dim": "256",
        "v_head_dim": "256",
        "dtype": "bfloat16",
        "kv_cache_dtype": "bf16",
        "quant_mode": "0",
        "tokens_per_block": "32",
        "mask_type": "1",
        "attention_input_type": "0",
        "cuda_graph": "false",
        "warmup": "1",
        "iters": "12",
        "lock_clock": "false",
        "isolation": "subprocess",
    }
    defaults.update(overrides)
    return _row(ATTENTION_CSV_COLUMNS, **defaults)


def test_moe_row_normalization_and_candidate_id_contract():
    case = case_spec_from_moe_row(_moe_row())
    assert case.module == "moe"
    assert case.world_size == 1
    assert measured_token_count(case) == 64
    requested = requested_config_for_case(case)
    assert requested["impl"] == "v2_module"
    assert requested["num_tokens"] == 64
    assert "timing" not in requested
    assert "isolation" not in requested
    assert "search" not in requested
    digest = short_config_hash(requested)
    candidate = make_candidate_id(case, requested)
    assert re.fullmatch(
        r"moe__v2_module__deepseek_v4_1_flash__ws1__tok64__[0-9a-f]{12}__time",
        candidate,
    )
    assert candidate.endswith(f"__{digest}__time")
    assert make_candidate_id(case, requested) == candidate


def test_candidate_id_changes_with_workload_and_search_override():
    case = case_spec_from_moe_row(_moe_row())
    first = make_run_spec(case)
    second = make_run_spec(case, {"backend": "OTHER"})
    smaller = case_spec_from_moe_row(_moe_row(num_tokens="32"))
    assert first.candidate_id != second.candidate_id
    assert first.candidate_id != make_candidate_id(smaller)
    assert "__tok64__" in first.candidate_id
    assert "__tok32__" in make_candidate_id(smaller)


def test_attention_token_count_context_generation_and_mixed():
    context = case_spec_from_attention_row(_attention_row())
    assert measured_token_count(context) == 16

    generation = case_spec_from_attention_row(
        _attention_row(phase="generation", seq_len="1", predicted_tokens_per_seq="3")
    )
    assert measured_token_count(generation) == 6

    mixed = case_spec_from_attention_row(
        _attention_row(
            phase="mixed",
            batch_size="3",
            seq_len="8",
            num_contexts="1",
            predicted_tokens_per_seq="2",
        )
    )
    assert mixed.workload["measured_q_rows"] == 1 * 8 + 2 * 2
    assert measured_token_count(mixed) == 12


def test_attention_quant_mode_must_match_kv_cache_dtype():
    with pytest.raises(ValueError, match="inconsistent"):
        case_spec_from_attention_row(_attention_row(kv_cache_dtype="fp8", quant_mode="0"))


def test_attention_lock_clock_is_normalized_into_timing():
    case = case_spec_from_attention_row(_attention_row(lock_clock="true"))
    assert case.timing["lock_clock"] is True


def test_unknown_implementations_are_rejected():
    assert MOE_IMPLS == {"v1_configurable", "v2_module"}
    assert ATTENTION_IMPLS == {"v1_gqa", "v1_mla", "v2_module", "v2_faked"}
    with pytest.raises(ValueError, match="impl"):
        case_spec_from_moe_row(_moe_row(impl="v2_unknown"))
    with pytest.raises(ValueError, match="impl"):
        case_spec_from_attention_row(_attention_row(impl="v2_unknown"))


def test_moe_isolation_defaults_to_subprocess_only_for_v2_module():
    assert case_spec_from_moe_row(_moe_row(isolation="")).config["isolation"] == "subprocess"
    v1 = case_spec_from_moe_row(_moe_row(impl="v1_configurable", isolation=""))
    assert v1.config["isolation"] == "inproc"


def test_quant_closed_set_is_enforced():
    with pytest.raises(ValueError, match="QuantAlgo"):
        case_spec_from_moe_row(_moe_row(quant="NOT_A_QUANT"))


def _write_csv(path: Path, columns, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows([{key: row.get(key, "") for key in columns} for row in rows])


def test_closed_csv_loading_accepts_smoke_files():
    root = Path(__file__).resolve().parents[1] / "cases"
    module, rows = load_case_rows(root / "smoke_moe.csv")
    assert module == "moe"
    assert len(rows) == 2
    module, rows = load_case_rows(root / "smoke_attention.csv")
    assert module == "attention"
    assert len(rows) == 3
    for row in rows:
        assert row.row["case_id"].endswith("_time")


def test_closed_attention_csv_only_accepts_registered_trailing_columns(tmp_path):
    columns = (*ATTENTION_CSV_COLUMNS, *ATTENTION_OPTIONAL_CSV_COLUMNS)
    path = tmp_path / "attention.csv"
    _write_csv(
        path,
        columns,
        [_attention_row(impl="v2_faked", attention_family="dsa", index_pattern="hotspot")],
    )
    module, rows = load_case_rows(path)
    assert module == "attention"
    assert case_spec_from_attention_row(rows[0].row).workload["index_pattern"] == "hotspot"
    for bad_columns in ((*columns, "other"), (columns[-1], *columns[:-1])):
        _write_csv(path, bad_columns, [_attention_row()])
        with pytest.raises(ValueError, match="matches no closed schema"):
            load_case_rows(path)


def test_closed_csv_loading_rejects_extra_column(tmp_path):
    columns = list(MOE_CSV_COLUMNS) + ["unregistered"]
    row = _moe_row()
    row["unregistered"] = "x"
    path = tmp_path / "bad.csv"
    _write_csv(path, columns, [row])
    with pytest.raises(ValueError, match="matches no closed schema"):
        load_case_rows(path)


def test_closed_csv_loading_rejects_missing_column(tmp_path):
    columns = list(MOE_CSV_COLUMNS)
    columns.remove("notes")
    path = tmp_path / "bad.csv"
    _write_csv(path, columns, [_moe_row()])
    with pytest.raises(ValueError, match="matches no closed schema"):
        load_case_rows(path)


def test_per_rank_num_tokens_json_is_normalized():
    case = case_spec_from_moe_row(
        _moe_row(per_rank_num_tokens=json.dumps([32, 32]), world_size="2")
    )
    assert case.workload["per_rank_num_tokens"] == (32, 32)
    with pytest.raises(ValueError, match="sums to"):
        case_spec_from_moe_row(_moe_row(per_rank_num_tokens=json.dumps([31, 32]), world_size="2"))
    with pytest.raises(ValueError, match="length"):
        case_spec_from_moe_row(_moe_row(per_rank_num_tokens=json.dumps([64]), world_size="2"))


def test_moe_closed_value_grammars_are_enforced():
    invalid_rows = [
        ({"comm_pattern": "not-a-pattern"}, "comm_pattern"),
        ({"expert_pattern": "also-bad"}, "expert_pattern"),
        ({"parallel_mode": "NOT_A_MODE"}, "parallel_mode"),
        ({"search": "not-a-search"}, "search"),
        ({"priority_group": "platinum"}, "priority_group"),
    ]
    for overrides, column in invalid_rows:
        with pytest.raises(ValueError, match=column):
            case_spec_from_moe_row(_moe_row(**overrides))

    case = case_spec_from_moe_row(
        _moe_row(
            comm_pattern="receiver_hotspot, hotness=0.70, rank=1",
            expert_pattern="powerlaw",
            search="backend, comm",
        )
    )
    assert case.workload["comm_pattern"] == "receiver_hotspot,hotness=0.7,rank=1"
    assert case.workload["expert_pattern"] == "powerlaw,alpha=0.8"
    assert case.config["search"] == "backend,comm"


def test_moe_parallel_mapping_invariant_and_named_layout_resolution():
    with pytest.raises(ValueError, match="non-simulated parallel mapping"):
        case_spec_from_moe_row(
            _moe_row(
                world_size="1",
                moe_ep_size="4",
                moe_tp_size="1",
                simulated_parallel="false",
            )
        )

    simulated = case_spec_from_moe_row(
        _moe_row(
            world_size="1",
            moe_ep_size="4",
            moe_tp_size="1",
            simulated_parallel="true",
        )
    )
    assert simulated.config["simulated_parallel"] is True
    assert simulated.config["moe_ep_size"] == 4

    named = case_spec_from_moe_row(
        _moe_row(
            world_size="4",
            parallel_mode="DEP",
            moe_ep_size="",
            moe_tp_size="",
            enable_attention_dp="",
            simulated_parallel="false",
        )
    )
    assert named.config["moe_ep_size"] == 4
    assert named.config["moe_tp_size"] == 1
    assert named.config["enable_attention_dp"] is True

    with pytest.raises(ValueError, match="requires explicit moe_ep_size"):
        case_spec_from_moe_row(_moe_row(moe_ep_size="", parallel_mode="CUSTOM"))


def test_case_spec_nested_mappings_are_deeply_immutable():
    case = case_spec_from_moe_row(_moe_row(per_rank_num_tokens=json.dumps([64])))
    with pytest.raises(TypeError):
        case.config["parallel_mode"] = "DEP"
    assert case.workload["per_rank_num_tokens"] == (64,)
    with pytest.raises(AttributeError):
        case.workload["per_rank_num_tokens"].append(64)


def test_duplicate_case_ids_in_one_csv_fail_with_file_and_line(tmp_path):
    path = tmp_path / "duplicate.csv"
    row = _moe_row()
    _write_csv(path, MOE_CSV_COLUMNS, [row, row])
    with pytest.raises(ValueError, match=r"duplicate\.csv:3: duplicate case_id.*duplicate\.csv:2"):
        load_case_rows(path)

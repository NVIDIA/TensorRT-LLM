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

"""CPU-only validation, normalization and pruning tests for attention_v1."""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest
from moduleperf.adapters.attention_v1 import AttentionV1Adapter
from moduleperf.adapters.base import ModuleAdapterSkip
from moduleperf.specs import ATTENTION_CSV_COLUMNS, RunContext, make_run_spec, measured_token_count

pytestmark = pytest.mark.cpu_only


def _row(**overrides):
    row = {column: "" for column in ATTENTION_CSV_COLUMNS}
    defaults = {
        "case_id": "attention__v1_gqa__unit_ctx__context__time",
        "enabled": "true",
        "priority_group": "smoke",
        "module": "attention",
        "impl": "v1_gqa",
        "model": "unit_gqa",
        "recipe": "v1_attention",
        "world_size": "1",
        "phase": "context",
        "attention_family": "gqa",
        "batch_size": "2",
        "seq_len": "8",
        "num_cached_tokens": "0",
        "predicted_tokens_per_seq": "1",
        "num_heads": "4",
        "num_kv_heads": "2",
        "head_dim": "64",
        "v_head_dim": "64",
        "dtype": "bfloat16",
        "kv_cache_dtype": "bf16",
        "quant_mode": "0",
        "tokens_per_block": "32",
        "cuda_graph": "false",
        "warmup": "1",
        "iters": "4",
        "lock_clock": "false",
        "isolation": "subprocess",
    }
    defaults.update({key: str(value) for key, value in overrides.items()})
    row.update(defaults)
    return row


def _mla_row(**overrides):
    defaults = {
        "case_id": "attention__v1_mla__unit_dec__generation__time",
        "impl": "v1_mla",
        "model": "unit_mla",
        "phase": "generation",
        "attention_family": "mla",
        "batch_size": "1",
        "seq_len": "1",
        "num_cached_tokens": "40",
        "num_heads": "8",
        "num_kv_heads": "1",
        "head_dim": "192",
        "v_head_dim": "128",
        "hidden_size": "1024",
        "q_lora_rank": "1536",
        "kv_lora_rank": "512",
        "qk_nope_head_dim": "128",
        "qk_rope_head_dim": "64",
        "tokens_per_block": "32",
        "max_position_embeddings": "4096",
    }
    defaults.update(overrides)
    return _row(**defaults)


def test_gqa_context_row_normalizes_defaults_and_expands_unpruned():
    adapter = AttentionV1Adapter()
    case = adapter.validate_row(_row())

    assert case.recipe == "v1_attention"
    assert case.workload["num_contexts"] == 2
    assert case.workload["measured_q_rows"] == 16
    assert measured_token_count(case) == 16
    assert case.config["tokens_per_block"] == 32
    assert case.config["page_size"] == 32
    assert case.config["rope_scaling_type"] == "none"

    runs = list(adapter.expand(case))
    assert len(runs) == 1
    assert runs[0].prune_reason is None
    assert re.fullmatch(
        r"attention__v1_gqa__unit_gqa__ws1__tok16__[0-9a-f]{12}__time",
        runs[0].candidate_id,
    )
    assert runs[0].requested_config["measured_q_rows"] == 16
    assert "isolation" not in runs[0].requested_config


def test_gqa_generation_row_uses_exact_predicted_q_rows():
    adapter = AttentionV1Adapter()
    case = adapter.validate_row(
        _row(
            case_id="attention__v1_gqa__unit_dec__generation__time",
            phase="generation",
            seq_len="1",
            num_cached_tokens="40",
        )
    )

    assert case.workload["num_contexts"] == 0
    assert case.workload["measured_q_rows"] == 2
    assert measured_token_count(case) == 2
    run = next(iter(adapter.expand(case)))
    assert run.prune_reason is None
    assert "__tok2__" in run.candidate_id


def test_mla_generation_row_normalizes_latent_geometry_and_yarn_defaults():
    adapter = AttentionV1Adapter()
    case = adapter.validate_row(_mla_row())

    assert case.workload["num_kv_heads"] == 1
    assert case.workload["head_dim"] == 192
    assert case.workload["measured_q_rows"] == 1
    assert case.workload["kv_lora_rank"] + case.workload["qk_rope_head_dim"] == 576
    assert case.config["rope_scaling_type"] == "yarn"
    assert case.config["rope_factor"] == 40.0
    assert case.config["rope_original_max_position_embeddings"] == 4096
    run = next(iter(adapter.expand(case)))
    assert run.prune_reason is None
    assert "__tok1__" in run.candidate_id


def test_mla_fp8_kv_cache_is_a_supported_harness_path():
    adapter = AttentionV1Adapter()
    case = adapter.validate_row(_mla_row(kv_cache_dtype="fp8", quant_mode="128"))
    assert next(iter(adapter.expand(case))).prune_reason is None


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"isolation": "inproc"}, "attention_requires_subprocess_isolation"),
        ({"world_size": "2"}, "attention_v1_world_size1_only"),
        (
            {
                "case_id": "attention__v1_gqa__unit_mixed__mixed__time",
                "phase": "mixed",
                "num_contexts": "1",
            },
            "v1_mixed_phase_not_implemented",
        ),
        (
            {
                "case_id": "attention__v1_gqa__unit_mtp__generation__time",
                "phase": "generation",
                "seq_len": "1",
                "predicted_tokens_per_seq": "2",
            },
            "v1_predicted_tokens_per_seq_gt1_not_implemented",
        ),
        (
            {"kv_cache_dtype": "nvfp4", "quant_mode": "8192"},
            "v1_nvfp4_kv_cache_not_implemented",
        ),
        (
            {"kv_cache_dtype": "fp8", "quant_mode": "128"},
            "v1_gqa_fp8_kv_cache_not_implemented",
        ),
        ({"attention_window_size": "32"}, "v1_attention_window_not_implemented"),
        ({"sinks": "true"}, "v1_attention_sinks_not_implemented"),
        (
            {"use_paged_context_fmha": "true"},
            "v1_use_paged_context_fmha_is_metadata_derived_not_forcible",
        ),
        ({"mask_type": "0"}, "v1_non_causal_mask_not_implemented"),
        ({"attention_input_type": "0"}, "v1_attention_input_type_is_thop_only"),
        ({"rope_scaling_type": "yarn"}, "v1_gqa_backend_rope_not_implemented"),
    ],
)
def test_well_formed_but_unsupported_gqa_rows_are_pruned_not_dropped(overrides, reason):
    adapter = AttentionV1Adapter()
    case = adapter.validate_row(_row(**overrides))
    run = next(iter(adapter.expand(case)))
    assert run.prune_reason is not None
    assert reason in run.prune_reason
    assert run.candidate_id.endswith("__time")


def test_mla_context_and_non_yarn_rows_are_pruned_not_dropped():
    adapter = AttentionV1Adapter()
    context = adapter.validate_row(
        _mla_row(
            case_id="attention__v1_mla__unit_ctx__context__time",
            phase="context",
            seq_len="8",
        )
    )
    assert "v1_mla_supports_generation_decode_only" in next(
        iter(adapter.expand(context))
    ).prune_reason

    no_yarn = adapter.validate_row(_mla_row(rope_scaling_type="none"))
    assert "v1_mla_requires_yarn_rope_recipe" in next(
        iter(adapter.expand(no_yarn))
    ).prune_reason


def test_v1_dsa_is_schema_valid_but_always_pruned_as_out_of_scope():
    adapter = AttentionV1Adapter()
    row = _row(
        case_id="attention__v1_dsa__unit_ctx__context__time",
        impl="v1_dsa",
        model="unit_dsa",
        attention_family="dsa",
        hidden_size="1024",
        q_lora_rank="1536",
        kv_lora_rank="512",
        qk_nope_head_dim="128",
        qk_rope_head_dim="64",
        index_n_heads="8",
        index_head_dim="128",
        index_topk="64",
    )
    case = adapter.validate_row(row)
    run = next(iter(adapter.expand(case)))
    assert run.prune_reason == (
        "v1_dsa_out_of_scope_requires_full_mla_module_indexer_and_deepgemm"
    )


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"attention_family": "mla"}, "v1_gqa requires attention_family"),
        ({"hidden_size": "1024"}, "hidden_size is not applicable to v1_gqa"),
        ({"v_head_dim": "32"}, "v_head_dim .* must equal head_dim"),
        ({"num_contexts": "1"}, "num_contexts must be batch_size"),
        ({"quant_mode": "128"}, "quant_mode=128 is inconsistent"),
    ],
)
def test_invalid_gqa_rows_fail_validation_loudly(overrides, match):
    adapter = AttentionV1Adapter()
    with pytest.raises(ValueError, match=match):
        adapter.validate_row(_row(**overrides))


def test_mla_head_dim_is_logical_qk_width_not_backend_latent_width():
    adapter = AttentionV1Adapter()
    with pytest.raises(ValueError, match="logical QK width"):
        adapter.validate_row(_mla_row(head_dim="576"))


def test_build_uses_requested_config_candidate_identity(monkeypatch):
    adapter = AttentionV1Adapter()
    case = adapter.validate_row(_row())
    run = make_run_spec(case, {"num_heads": 8})
    captured = []

    def fake_build_fixture(config, *, device):
        captured.append((config, device))
        return SimpleNamespace(
            backend=object(),
            introspection=lambda: {"impl": config.impl, "num_heads": config.num_heads},
            weight_layout="unit-layout",
            layout_version="unit-layout/v1",
        )

    monkeypatch.setattr(
        "moduleperf.adapters.attention_v1.build_fixture", fake_build_fixture
    )
    ctx = RunContext(
        rank=0,
        world_size=1,
        device="cuda:0",
        act_dtype=None,
        random_seed=0,
        isolation="subprocess",
        work_dir="/tmp",
        env={},
    )
    handle = adapter.build(run, ctx)
    assert captured[0][0].num_heads == 8
    assert captured[0][1] == "cuda:0"
    assert handle.introspection["actual_config"]["num_heads"] == 8


@pytest.mark.parametrize("exc_type", (ImportError, AttributeError))
def test_build_runtime_api_mismatch_becomes_version_incompatible_skip(monkeypatch, tmp_path, exc_type):
    adapter = AttentionV1Adapter()
    case = adapter.validate_row(_row())
    run = make_run_spec(case)
    message = "unit runtime API is absent from this wheel"

    def fake_build_fixture(config, *, device):
        raise exc_type(message)

    monkeypatch.setattr(
        "moduleperf.adapters.attention_v1.build_fixture", fake_build_fixture
    )
    ctx = RunContext(
        rank=0,
        world_size=1,
        device="cuda:0",
        act_dtype=None,
        random_seed=0,
        isolation="subprocess",
        work_dir=str(tmp_path),
        env={},
    )
    with pytest.raises(ModuleAdapterSkip) as caught:
        adapter.build(run, ctx)
    assert str(caught.value) == f"version_incompatible:{exc_type.__name__}: {message}"


def test_build_runtime_logic_error_is_not_converted_to_skip(monkeypatch, tmp_path):
    adapter = AttentionV1Adapter()
    case = adapter.validate_row(_row())
    run = make_run_spec(case)

    def fake_build_fixture(config, *, device):
        raise RuntimeError("unit genuine construction bug")

    monkeypatch.setattr(
        "moduleperf.adapters.attention_v1.build_fixture", fake_build_fixture
    )
    ctx = RunContext(
        rank=0,
        world_size=1,
        device="cuda:0",
        act_dtype=None,
        random_seed=0,
        isolation="subprocess",
        work_dir=str(tmp_path),
        env={},
    )
    with pytest.raises(RuntimeError, match="unit genuine construction bug"):
        adapter.build(run, ctx)


def test_closed_row_shape_is_enforced_without_cuda_import():
    adapter = AttentionV1Adapter()
    row = _row()
    del row["case_id"]
    with pytest.raises(ValueError, match="missing columns: case_id"):
        adapter.validate_row(row)

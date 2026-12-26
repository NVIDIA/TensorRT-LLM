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

"""CPU-only config, dispatch and validation tests for the whole attention modules."""

from __future__ import annotations

import csv
import json
import re
import sys
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from moduleperf.adapters import attention_v1
from moduleperf.adapters.attention_v1 import AttentionV1Adapter
from moduleperf.adapters.base import InputPack, ModuleAdapterSkip, ModuleHandle
from moduleperf.recipes import v1_attention
from moduleperf.runner import isolation, worker
from moduleperf.runner.report import validate_raw_row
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


def test_mla_fp8_kv_cache_is_supported():
    adapter = AttentionV1Adapter()
    case = adapter.validate_row(_mla_row(kv_cache_dtype="fp8", quant_mode="128"))
    assert next(iter(adapter.expand(case))).prune_reason is None


def test_mla_fp16_activations_are_pruned_by_the_production_bmm_constraint():
    adapter = AttentionV1Adapter()
    case = adapter.validate_row(_mla_row(dtype="float16"))
    assert (
        "v1_mla_float16_activation_not_supported" in next(iter(adapter.expand(case))).prune_reason
    )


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
    assert (
        "v1_mla_supports_generation_decode_only" in next(iter(adapter.expand(context))).prune_reason
    )

    no_yarn = adapter.validate_row(_mla_row(rope_scaling_type="none"))
    assert "v1_mla_requires_yarn_rope_recipe" in next(iter(adapter.expand(no_yarn))).prune_reason


@pytest.mark.parametrize("column", ["index_n_heads", "index_head_dim", "index_topk"])
def test_sparse_indexer_columns_are_rejected_by_v1_routes(column):
    adapter = AttentionV1Adapter()
    with pytest.raises(ValueError, match=f"{column} is not applicable to v1_gqa"):
        adapter.validate_row(_row(**{column: "8"}))
    with pytest.raises(ValueError, match=f"{column} is DSA-only and is not supported by v1_mla"):
        adapter.validate_row(_mla_row(**{column: "8"}))


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"attention_family": "mla"}, "v1_gqa requires attention_family"),
        ({"kv_lora_rank": "512"}, "kv_lora_rank is not applicable to v1_gqa"),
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


def _run_context(*, random_seed: int = 0) -> RunContext:
    return RunContext(
        rank=0,
        world_size=1,
        device="cuda:0",
        act_dtype=None,
        random_seed=random_seed,
        isolation="subprocess",
        work_dir="/tmp",
        env={},
    )


@pytest.mark.parametrize("row_factory", [_row, _mla_row])
@pytest.mark.parametrize("status", ["success", "skipped"])
def test_resume_reexecutes_old_attention_rows_and_reuses_current_rows(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    row_factory: Callable[[], dict[str, str]],
    status: str,
) -> None:
    adapter = AttentionV1Adapter()
    case = adapter.validate_row(row_factory())
    run = next(iter(adapter.expand(case)))
    entry = worker.PlanEntry(case, run, adapter, adapter.name)
    ctx = _run_context()
    timing = worker.timing_config_from_case(case)
    current = worker.make_terminal_result(
        run, ctx, timing, status="skipped", reason="version_incompatible: missing unit module"
    ).to_dict()
    legacy_version = "unknown"
    current_version = f"trtllm_attention_{case.impl}/v2"
    if status == "success":
        current.update(status="success", skip_reason=None)
        current["actual_config"] = {"impl": case.impl}
        current["latency_ms"]["score"] = 0.321
        current["weight_provenance"].update(
            weight_source="synthetic",
            weight_layout="production module",
            layout_version=current_version,
        )
        legacy_version = f"trtllm_attention_{case.impl}/v1"
    legacy = {
        **current,
        "latency_ms": {**current["latency_ms"], "score": 0.123 if status == "success" else None},
        "weight_provenance": {**current["weight_provenance"], "layout_version": legacy_version},
    }
    validate_raw_row(legacy)
    checkpoint = tmp_path / "results.json"
    checkpoint.write_text(json.dumps({"results": [legacy]}), encoding="utf-8")
    assert worker.load_resume_state(checkpoint) == ({}, [])

    runner = Mock(return_value=current)
    monkeypatch.setattr(isolation, "run_candidate_isolated", runner)
    first = worker.execute_plan([entry], ctx, resume_from=checkpoint, output_file=checkpoint)
    runner.assert_called_once_with(run, adapter.name, ctx, timing, timeout_s=None)
    assert first["results"] == [current]
    assert first["results"][0]["weight_provenance"]["layout_version"] == current_version

    resumed = worker.execute_plan([entry], ctx, resume_from=checkpoint)
    assert runner.call_count == 1
    assert resumed["results"] == first["results"]


def _smoke_rows() -> list[dict[str, str]]:
    with (Path(__file__).parents[1] / "cases" / "smoke_attention.csv").open(newline="") as csv_file:
        return list(csv.DictReader(csv_file))


@pytest.mark.parametrize("row", _smoke_rows(), ids=lambda row: row["case_id"])
def test_smoke_rows_build_hf_configs_and_packed_inputs_on_cpu(row):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    adapter = AttentionV1Adapter()
    case = adapter.validate_row(row)
    run = next(iter(adapter.expand(case)))
    assert run.prune_reason is None
    config = v1_attention.config_from_mappings(
        {}, run.requested_config, impl=case.impl, phase=case.phase
    )
    hf_config = v1_attention.build_hf_config(config)
    assert hf_config.torch_dtype == torch.bfloat16
    assert hf_config.num_hidden_layers == 1
    assert hf_config.max_position_embeddings == int(row["max_position_embeddings"])
    rope = hf_config.rope_scaling
    rope_theta = (rope or {}).get("rope_theta", getattr(hf_config, "rope_theta", None))
    assert rope_theta == float(row["rope_theta"])
    if case.impl == "v1_mla":
        assert isinstance(hf_config, transformers.DeepseekV3Config)
        assert hf_config.hidden_size == 1024
        assert hf_config.num_attention_heads == hf_config.num_key_value_heads == 8
        assert config.num_kv_heads == 1
        assert config.latent_dim == 576
        assert hf_config.q_lora_rank == 1536
        assert hf_config.kv_lora_rank == 512
        assert hf_config.qk_nope_head_dim == hf_config.v_head_dim == 128
        assert hf_config.qk_rope_head_dim == 64
        assert rope["rope_type"] == "yarn"
        for name in (
            "factor",
            "beta_fast",
            "beta_slow",
            "mscale",
            "mscale_all_dim",
            "original_max_position_embeddings",
        ):
            assert rope[name] == float(row[f"rope_{name}"])
        expected_positions = [40]
    else:
        assert isinstance(hf_config, transformers.LlamaConfig)
        assert hf_config.hidden_size == 256
        assert hf_config.num_attention_heads == 4
        assert hf_config.num_key_value_heads == 2
        assert hf_config.head_dim == 64
        expected_positions = list(range(16)) if case.phase == "context" else [40, 40]

    fixture = SimpleNamespace(config=config, device=torch.device("cpu"))
    tensors, shapes = v1_attention.make_input_tensors(fixture, 123)
    assert set(tensors) == {"hidden_states", "position_ids"}
    assert tensors["hidden_states"].shape == (len(expected_positions), hf_config.hidden_size)
    assert shapes == {
        "hidden_states_shape": list(tensors["hidden_states"].shape),
        "position_ids_shape": [1, len(expected_positions)],
    }
    assert tensors["position_ids"].dtype == torch.int32
    assert tensors["position_ids"].tolist() == [expected_positions]
    repeat, _ = v1_attention.make_input_tensors(fixture, 123)
    assert torch.equal(tensors["hidden_states"], repeat["hidden_states"])


def test_gqa_explicit_hidden_size_is_preserved():
    pytest.importorskip("transformers")
    pytest.importorskip("torch")
    adapter = AttentionV1Adapter()
    run = next(iter(adapter.expand(adapter.validate_row(_row(hidden_size="768")))))
    config = v1_attention.config_from_mappings(
        {}, run.requested_config, impl="v1_gqa", phase="context"
    )
    hf_config = v1_attention.build_hf_config(config)
    assert hf_config.hidden_size == 768
    assert hf_config.head_dim == 64


def test_build_uses_requested_config_candidate_identity(monkeypatch):
    adapter = AttentionV1Adapter()
    case = adapter.validate_row(_row())
    run = make_run_spec(case, {"num_heads": 8})
    captured = []

    module = object()

    def fake_build_fixture(config, *, attention_class, device, weight_seed):
        captured.append((config, device, weight_seed))
        return SimpleNamespace(
            module=module,
            introspection=lambda: {"impl": config.impl, "num_heads": config.num_heads},
            weight_layout="unit-layout",
            layout_version="unit-layout/v1",
        )

    monkeypatch.setattr(attention_v1, "_import_production_attention", lambda impl: object)
    monkeypatch.setattr(attention_v1, "build_fixture", fake_build_fixture)
    handle = adapter.build(run, _run_context())
    assert captured[0][0].num_heads == 8
    assert captured[0][0].hidden_size == 512
    assert captured[0][1] == "cuda:0"
    assert handle.module is module
    assert handle.introspection["actual_config"]["num_heads"] == 8
    assert handle.introspection["weight_provenance"]["weight_seed"] == captured[0][2]
    adapter.build(run, _run_context())
    assert captured[0][2] == captured[1][2]
    override = adapter.build(run, _run_context(random_seed=42))
    assert override.introspection["weight_provenance"]["weight_seed"] == captured[2][2]
    assert captured[2][2] != captured[0][2]


def test_mla_constructs_yarn_tables_on_host_then_moves_module(monkeypatch):
    torch = pytest.importorskip("torch")
    adapter = AttentionV1Adapter()
    row = next(row for row in _smoke_rows() if row["impl"] == "v1_mla")
    case = adapter.validate_row(row)
    run = next(iter(adapter.expand(case)))
    config = v1_attention.config_from_mappings(
        {}, run.requested_config, impl=case.impl, phase=case.phase
    )
    device = torch.device("meta")  # Non-CPU placement without requiring CUDA.
    stream = object()
    model_config = SimpleNamespace()

    class HostTableAttention(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            assert kwargs == {
                "model_config": model_config,
                "layer_idx": 0,
                "aux_stream_dict": {"attention": stream},
            }
            # Like the production YaRN builder, convert a device-unspecified
            # factory result to NumPy; a non-CPU default breaks construction.
            assert torch.arange(1).numpy().tolist() == [0]
            self.weight = torch.nn.Parameter(torch.empty(1))
            self.register_buffer("buffer", torch.empty(1))

    def make_stream(*, device):
        assert device.type == "meta"
        return stream

    monkeypatch.setattr(torch.cuda, "Stream", make_stream)
    monkeypatch.setitem(
        sys.modules,
        "tensorrt_llm._torch.utils",
        SimpleNamespace(AuxStreamType=SimpleNamespace(Attention="attention")),
    )
    with torch.device(device):
        module = v1_attention._construct_attention(  # pylint: disable=protected-access
            HostTableAttention, model_config, config, device
        )
    assert module.weight.device == device
    assert module.buffer.device == device


@pytest.mark.parametrize(
    ("row_factory", "module_path", "class_name"),
    [
        (_row, "tensorrt_llm._torch.models.modeling_llama", "LlamaAttention"),
        (_mla_row, "tensorrt_llm._torch.models.modeling_deepseekv3", "DeepseekV3Attention"),
    ],
)
def test_binds_production_class_and_propagates_constructor_typeerror(
    monkeypatch, row_factory, module_path, class_name
):
    torch = pytest.importorskip("torch")
    adapter = AttentionV1Adapter()
    run = next(iter(adapter.expand(adapter.validate_row(row_factory()))))

    class RenamedConstructorArg(torch.nn.Module):
        def __init__(self, *, renamed_config, layer_idx, aux_stream_dict=None):
            pytest.fail("The old model_config keyword should not bind")

    def fake_import(name):
        assert name == module_path
        return SimpleNamespace(**{class_name: RenamedConstructorArg})

    def cpu_build_fixture(config, *, attention_class, device, weight_seed):
        assert attention_class is RenamedConstructorArg
        return v1_attention._construct_attention(  # pylint: disable=protected-access
            attention_class, SimpleNamespace(), config, torch.device("cpu")
        )

    monkeypatch.setattr(attention_v1, "import_module", fake_import)
    monkeypatch.setattr(attention_v1, "build_fixture", cpu_build_fixture)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: object())
    monkeypatch.setitem(
        sys.modules,
        "tensorrt_llm._torch.utils",
        SimpleNamespace(AuxStreamType=SimpleNamespace(Attention="attention")),
    )
    with pytest.raises(TypeError, match="unexpected keyword argument 'model_config'"):
        adapter.build(run, _run_context())


@pytest.mark.parametrize("missing_class", [False, True], ids=["module", "class"])
def test_only_absent_production_target_is_version_incompatible(monkeypatch, missing_class):
    adapter = AttentionV1Adapter()
    run = next(iter(adapter.expand(adapter.validate_row(_row()))))

    def fake_import(name):
        if missing_class:
            return SimpleNamespace()
        raise ModuleNotFoundError(name=name)

    monkeypatch.setattr(attention_v1, "import_module", fake_import)
    with pytest.raises(ModuleAdapterSkip, match="version_incompatible: missing .*modeling_llama"):
        adapter.build(run, _run_context())


def test_transitive_import_error_is_not_converted_to_skip(monkeypatch):
    adapter = AttentionV1Adapter()
    run = next(iter(adapter.expand(adapter.validate_row(_row()))))

    def fake_import(name):
        raise ModuleNotFoundError("missing transitive dependency", name="production_dependency")

    monkeypatch.setattr(attention_v1, "import_module", fake_import)
    with pytest.raises(ImportError, match="transitive dependency"):
        adapter.build(run, _run_context())


@pytest.mark.parametrize("exc_type", (ImportError, AttributeError, RuntimeError))
def test_build_runtime_api_errors_are_not_converted_to_skip(monkeypatch, exc_type):
    adapter = AttentionV1Adapter()
    run = next(iter(adapter.expand(adapter.validate_row(_row()))))

    def fake_build_fixture(*args, **kwargs):
        raise exc_type("unit genuine construction or weight loading bug")

    monkeypatch.setattr(attention_v1, "_import_production_attention", lambda impl: object)
    monkeypatch.setattr(attention_v1, "build_fixture", fake_build_fixture)
    with pytest.raises(exc_type, match="construction or weight loading bug"):
        adapter.build(run, _run_context())


def test_timed_call_uses_one_production_forward_and_propagates_keyword_changes(monkeypatch):
    events = []
    expected_attrs = {"attention_metadata": object()}
    positions, hidden, metadata, output = (object() for _ in range(4))

    @contextmanager
    def model_extra_attrs(attrs):
        assert attrs is expected_attrs
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    def forward(*, position_ids, hidden_states, attn_metadata):
        events.append("forward")
        assert (position_ids, hidden_states, attn_metadata) == (positions, hidden, metadata)
        return output

    monkeypatch.setitem(
        sys.modules,
        "tensorrt_llm._torch.utils",
        SimpleNamespace(model_extra_attrs=model_extra_attrs),
    )
    fixture = SimpleNamespace(metadata=metadata, extra_attrs=expected_attrs)
    module = SimpleNamespace(forward=forward)
    handle = ModuleHandle(module=module, state={"fixture": fixture}, introspection={})
    inputs = InputPack(
        tensors={"position_ids": positions, "hidden_states": hidden}, metadata={}, seed=0
    )
    timed_call = AttentionV1Adapter().run(handle, inputs)
    assert events == []
    assert timed_call() is output
    assert events == ["enter", "forward", "exit"]

    module.forward = lambda *, position_ids, renamed_hidden_states, attn_metadata: None
    with pytest.raises(TypeError, match="unexpected keyword argument 'hidden_states'"):
        timed_call()
    assert events == ["enter", "forward", "exit", "enter", "exit"]


def test_closed_row_shape_is_enforced_without_cuda_import():
    adapter = AttentionV1Adapter()
    row = _row()
    del row["case_id"]
    with pytest.raises(ValueError, match="missing columns: case_id"):
        adapter.validate_row(row)

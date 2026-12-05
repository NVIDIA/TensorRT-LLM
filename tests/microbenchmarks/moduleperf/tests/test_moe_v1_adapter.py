# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only contract tests for the V1 ConfigurableMoE adapter."""

from __future__ import annotations

import sys
import types
from contextlib import contextmanager

import pytest
from moduleperf.adapters.base import InputPack, ModuleAdapterSkip, ModuleHandle
from moduleperf.adapters.moe_v1 import MoeV1Adapter, v1_weight_provenance
from moduleperf.recipes.moe_v1_models import get_v1_model_info
from moduleperf.specs import MOE_CSV_COLUMNS, RunContext

pytestmark = pytest.mark.cpu_only


def _row(**updates):
    row = {column: "" for column in MOE_CSV_COLUMNS}
    row.update(
        {
            "case_id": "moe__muse_spark_open__bench_preset__moe__time",
            "enabled": "true",
            "priority_group": "p0",
            "module": "moe",
            "phase": "moe",
            "impl": "v1_configurable",
            "model": "muse_spark_open",
            "world_size": "4",
            "simulated_parallel": "false",
            "num_tokens": "1024",
            "routing_mode": "native",
            "comm_pattern": "balanced_alltoall",
            "expert_pattern": "balanced",
            "routing_seed": "0",
            "parallel_mode": "CUSTOM",
            "moe_ep_size": "4",
            "moe_tp_size": "1",
            "enable_attention_dp": "false",
            "comm_method": "AUTO",
            "cuda_graph": "true",
            "quant": "NVFP4",
            "dtype": "bfloat16",
            "warmup": "3",
            "iters": "10",
            "search": "none",
            "max_configs": "1",
            "time_budget_minutes": "20",
            "isolation": "subprocess",
        }
    )
    row.update(updates)
    return row


def test_builtin_preset_metadata_is_cpu_readable_without_torch():
    muse = get_v1_model_info("muse_spark_open")
    assert muse.num_experts == 256
    assert muse.top_k == 8
    assert muse.hidden_size == 4096
    assert muse.intermediate_size == 4096
    assert muse.routing_method == "MUSE_SPARK_OPEN"
    assert muse.router_fp32 is True
    assert muse.post_expert_norm_eps == pytest.approx(1e-8)

    reflection = get_v1_model_info("reflection_beam")
    assert reflection.hidden_size == 5120
    assert reflection.intermediate_size == 2560
    assert reflection.routing_method == "DEEPSEEK_V3"
    assert reflection.n_group == 8
    assert reflection.topk_group == 4


def test_validate_row_normalizes_declaration_shape_and_model_geometry():
    case = MoeV1Adapter().validate_row(_row())
    assert case.impl == "v1_configurable"
    assert case.config["backend"] == "TRTLLM"  # bench_moe CLI default
    assert case.config["comm_method"] == "AUTO"
    assert case.config["dtype"] == "bfloat16"
    assert case.config["quant"] == "NVFP4"
    assert case.provenance["quant_source"] == "row"
    assert case.provenance["model_preset_source"] == "bench_moe.specs.BUILT_IN_MODELS"
    assert case.workload["num_experts"] == 256
    assert case.workload["top_k"] == 8
    assert case.workload["hidden_size"] == 4096
    assert case.workload["intermediate_size"] == 4096
    assert case.workload["routing_method"] == "MUSE_SPARK_OPEN"


def test_validate_row_blank_quant_inherits_or_marks_no_quant_explicitly():
    case = MoeV1Adapter().validate_row(_row(quant=""))
    assert case.config["quant"] == "NO_QUANT"
    assert case.provenance["quant_source"] == "default_no_quant"


def test_validate_row_rejects_unknown_model_recipe_and_simulated_parallel():
    adapter = MoeV1Adapter()
    with pytest.raises(ValueError, match="unknown V1 MoE model preset"):
        adapter.validate_row(_row(model="not_a_builtin"))
    with pytest.raises(ValueError, match="does not use the recipe column"):
        adapter.validate_row(_row(recipe="some_recipe"))
    with pytest.raises(ValueError, match="simulated_parallel=true"):
        adapter.validate_row(_row(simulated_parallel="true"))


def test_validate_row_rejects_non_dp_explicit_per_rank_shape():
    adapter = MoeV1Adapter()
    with pytest.raises(ValueError, match="non-attention-DP replicated batches"):
        adapter.validate_row(_row(per_rank_num_tokens="[256, 256, 256, 256]"))


def test_search_none_valid_declaration_candidate_is_unpruned():
    case = MoeV1Adapter().validate_row(_row())
    runs = list(MoeV1Adapter().expand(case))
    assert len(runs) == 1
    assert runs[0].prune_reason is None
    assert runs[0].requested_config["backend"] == "TRTLLM"
    assert runs[0].requested_config["moe_ep_size"] == 4
    assert runs[0].requested_config["moe_tp_size"] == 1


def test_build_missing_bench_moe_api_becomes_version_incompatible_skip(monkeypatch, tmp_path):
    torch_mod = types.ModuleType("torch")
    bench_pkg = types.ModuleType("bench_moe")
    bench_pkg.__path__ = []
    build_mod = types.ModuleType("bench_moe.build")
    bench_pkg.build = build_mod
    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "bench_moe", bench_pkg)
    monkeypatch.setitem(sys.modules, "bench_moe.build", build_mod)

    adapter = MoeV1Adapter()
    case = adapter.validate_row(_row())
    run = list(adapter.expand(case))[0]
    ctx = RunContext(
        rank=0,
        world_size=4,
        device="cuda:0",
        act_dtype=None,
        random_seed=0,
        isolation="subprocess",
        work_dir=str(tmp_path),
        env={},
    )
    with pytest.raises(ModuleAdapterSkip) as caught:
        adapter.build(run, ctx)
    reason = str(caught.value)
    assert reason.startswith("version_incompatible:ImportError:")
    assert "_backend_name_from_module" in reason


def test_forced_comm_on_custom_non_dp_candidate_is_recorded_as_pruned():
    case = MoeV1Adapter().validate_row(_row(comm_method="NVLINK_ONE_SIDED"))
    run = list(MoeV1Adapter().expand(case))[0]
    assert run.requested_config["comm_method"] == "NVLINK_ONE_SIDED"
    assert run.prune_reason is not None
    assert run.prune_reason.startswith("invalid_comm_layout:")
    assert "requires enable_attention_dp=True" in run.prune_reason


def test_comm_search_on_non_dp_mode_keeps_the_valid_auto_candidate():
    adapter = MoeV1Adapter()
    case = adapter.validate_row(
        _row(parallel_mode="TTP", moe_ep_size="1", moe_tp_size="4", search="comm", max_configs="")
    )
    runs = list(adapter.expand(case))
    assert len(runs) == 1
    assert runs[0].requested_config["comm_method"] == "AUTO"
    assert runs[0].prune_reason is None


def test_backend_search_expands_all_backends_and_preserves_prune_rows():
    adapter = MoeV1Adapter()
    case = adapter.validate_row(_row(model="reflection_beam", search="backend", max_configs=""))
    runs = list(adapter.expand(case))
    assert len(runs) == 7
    assert len({run.candidate_id for run in runs}) == 7
    by_backend = {run.requested_config["backend"]: run for run in runs}
    assert by_backend["DENSEGEMM"].prune_reason is not None
    assert "DENSEGEMM does not support EP" in by_backend["DENSEGEMM"].prune_reason
    assert by_backend["MEGAMOE_DEEPGEMM"].requested_config["comm_method"] == "NONE"
    assert by_backend["MEGAMOE_DEEPGEMM"].prune_reason is not None
    assert "does not support TEP" in by_backend["MEGAMOE_DEEPGEMM"].prune_reason
    assert by_backend["TRTLLM"].prune_reason is None
    assert by_backend["CUTLASS"].prune_reason is None


def test_parallel_search_materializes_named_layouts_into_candidate_identity():
    adapter = MoeV1Adapter()
    case = adapter.validate_row(_row(model="reflection_beam", search="parallel", max_configs=""))
    runs = list(adapter.expand(case))
    by_mode = {run.requested_config["parallel_mode"]: run for run in runs}
    assert set(by_mode) == {"DEP", "TEP", "DTP", "TTP", "DTP2EP2", "TTP2EP2"}
    assert by_mode["DEP"].requested_config["moe_ep_size"] == 4
    assert by_mode["DEP"].requested_config["moe_tp_size"] == 1
    assert by_mode["DEP"].requested_config["enable_attention_dp"] is True
    assert by_mode["TTP"].requested_config["moe_ep_size"] == 1
    assert by_mode["TTP"].requested_config["moe_tp_size"] == 4
    assert by_mode["TTP"].requested_config["enable_attention_dp"] is False
    assert by_mode["DTP2EP2"].requested_config["moe_ep_size"] == 2
    assert by_mode["DTP2EP2"].requested_config["moe_tp_size"] == 2
    assert len({run.candidate_id for run in runs}) == len(runs)


def test_muse_layout_pruning_follows_bench_pure_ep_tp_rule():
    adapter = MoeV1Adapter()
    case = adapter.validate_row(_row(search="parallel", max_configs=""))
    runs = list(adapter.expand(case))
    by_mode = {run.requested_config["parallel_mode"]: run for run in runs}
    assert by_mode["TEP"].prune_reason is None
    assert by_mode["TTP"].prune_reason is None
    assert by_mode["DEP"].prune_reason is None
    assert by_mode["DTP"].prune_reason is not None
    assert "pure MoE EP or pure MoE TP" in by_mode["DTP"].prune_reason
    assert by_mode["DTP2EP2"].prune_reason is not None


def test_cuda_graph_search_off_base_value_is_pruned_not_mismeasured():
    adapter = MoeV1Adapter()
    case = adapter.validate_row(_row(search="cuda_graph", max_configs=""))
    runs = list(adapter.expand(case))
    assert len(runs) == 2
    by_graph = {run.requested_config["cuda_graph"]: run for run in runs}
    assert by_graph[True].prune_reason is None
    assert by_graph[False].prune_reason is not None
    assert by_graph[False].prune_reason.startswith("unsupported_search_axis:cuda_graph")


def test_injected_runtime_feasibility_reason_is_machine_recorded():
    def checker(requested, info, world_size):
        assert info.name == "muse_spark_open"
        assert world_size == 4
        return "runtime_backend_ineligible:unit-test-verdict"

    adapter = MoeV1Adapter(feasibility_checker=checker)
    case = adapter.validate_row(_row())
    run = list(adapter.expand(case))[0]
    assert run.prune_reason == "runtime_backend_ineligible:unit-test-verdict"


def test_weight_provenance_is_meaningful_and_deterministic():
    first = v1_weight_provenance(model_key="muse_spark_open", quant_algo="NVFP4", weight_seed=123)
    second = v1_weight_provenance(model_key="muse_spark_open", quant_algo="NVFP4", weight_seed=123)
    assert first == second
    for key in ("recipe", "weight_source", "weight_layout", "layout_version"):
        assert first[key]
        assert first[key] != "unknown"
    assert first["checkpoint"] is None
    assert first["construction_path"] == "bench_moe.build._build_moe_module"
    assert first["weight_seed"] == 123
    assert first["weight_seed_scope"] == "candidate_and_random_seed_rank_independent"


def test_run_autotunes_before_returning_plain_forward_callable(monkeypatch):
    calls = []
    autotune_calls = []
    discard_scopes = []

    class DummyMoe:
        def forward(self, x, router_logits, all_rank_num_tokens=None):
            calls.append((x, router_logits, all_rank_num_tokens))
            return "out"

    def fake_run_autotune(moe, x, router_logits, all_rank_num_tokens, fast_autotune):
        autotune_calls.append((moe, x, router_logits, all_rank_num_tokens, fast_autotune))
        return "success"

    @contextmanager
    def fake_discard(values):
        discard_scopes.append(values)
        yield

    bench_pkg = types.ModuleType("bench_moe")
    bench_pkg.__path__ = []
    timing_mod = types.ModuleType("bench_moe.timing")
    timing_mod._run_autotune = fake_run_autotune
    bench_pkg.timing = timing_mod
    trtllm_pkg = types.ModuleType("tensorrt_llm")
    trtllm_pkg.__path__ = []
    trt_torch_pkg = types.ModuleType("tensorrt_llm._torch")
    trt_torch_pkg.__path__ = []
    nccl_mod = types.ModuleType("tensorrt_llm._torch.nccl_window_tensor_scope")
    nccl_mod.discard_nccl_window_tensor_outputs = fake_discard
    trtllm_pkg._torch = trt_torch_pkg
    trt_torch_pkg.nccl_window_tensor_scope = nccl_mod
    monkeypatch.setitem(sys.modules, "bench_moe", bench_pkg)
    monkeypatch.setitem(sys.modules, "bench_moe.timing", timing_mod)
    monkeypatch.setitem(sys.modules, "tensorrt_llm", trtllm_pkg)
    monkeypatch.setitem(sys.modules, "tensorrt_llm._torch", trt_torch_pkg)
    monkeypatch.setitem(sys.modules, "tensorrt_llm._torch.nccl_window_tensor_scope", nccl_mod)

    adapter = MoeV1Adapter()
    moe = DummyMoe()
    handle = ModuleHandle(module=moe, state={}, introspection={"actual_config": {}})
    inputs = InputPack(
        tensors={"x": "x-value", "router_logits": "logits-value"},
        metadata={"all_rank_num_tokens": [3, 4], "forced_routing_active": False},
        seed=7,
    )
    timed = adapter.run(handle, inputs)
    assert callable(timed)
    assert autotune_calls == [(moe, "x-value", "logits-value", [3, 4], False)]
    assert calls == []
    assert handle.state["bench_moe_autotune_status"] == "success"
    assert handle.introspection["actual_config"]["bench_moe_autotune_status"] == "success"

    assert timed() == "out"
    assert calls == [("x-value", "logits-value", [3, 4])]
    assert discard_scopes == [("x-value", "logits-value")]

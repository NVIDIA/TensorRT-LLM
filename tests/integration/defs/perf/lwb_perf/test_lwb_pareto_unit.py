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
"""CPU-only unit tests for LWB Pareto runner helpers and QA test list."""

from __future__ import annotations

import contextlib
import sys
import types
from pathlib import Path

import pytest
import yaml

from .pareto_runner import (
    DEFAULT_PARETO_WORKLOADS,
    MODEL_SPECS,
    _allocate_workload_batch,
    _build_llm_args_kwargs,
    aggregate_module_breakdown_ms,
    classify_submodule_bucket,
    compute_proxy_metrics,
    detect_total_layers,
    pareto_cuda_graph_batch_sizes,
    parse_layer_window,
    resolve_model_path,
    select_workloads,
    validate_pareto_payload,
)
from .test_lwb_pareto import PARETO_CASES

QA_TEST_LIST = Path(__file__).resolve().parents[3] / "test_lists" / "qa" / "llm_lwb_module_perf.yml"


def _valid_payload(model_key: str) -> dict:
    spec = MODEL_SPECS[model_key]
    cases = []
    for w in DEFAULT_PARETO_WORKLOADS:
        probed = None
        if spec.supports_module_probe and w["probe"]:
            probed = {
                "engine_ms_max_rank": 42.5,
                "model_ms_max_rank": 42.5,
                "probe": {"module_breakdown_ms": {"attention": 18.0, "moe": 21.0}},
            }
        cases.append(
            {
                "id": w["id"],
                "kind": w["kind"],
                "region": w["region"],
                "status": "OK",
                "unprobed": {"engine_ms_max_rank": 12.3},
                "probed": probed,
            }
        )
    return {
        "model_name": spec.name,
        "probe_available": spec.supports_module_probe,
        "cases": cases,
    }


@pytest.mark.cpu_only
def test_parse_layer_window_valid_and_invalid() -> None:
    assert parse_layer_window("full", 45) == (0, 45)
    assert parse_layer_window("0:12", 45) == (0, 12)
    assert parse_layer_window("[0,16)", 93) == (0, 16)
    with pytest.raises(ValueError, match="start=0"):
        parse_layer_window("8:16", 45)
    with pytest.raises(ValueError, match="outside"):
        parse_layer_window("0:99", 45)


@pytest.mark.cpu_only
def test_pareto_cuda_graph_batch_sizes_match_decode_matrix() -> None:
    sizes = pareto_cuda_graph_batch_sizes(DEFAULT_PARETO_WORKLOADS, max_batch_size=256)
    assert sizes == [1, 4, 8, 16, 32, 64, 128, 256]
    capped = pareto_cuda_graph_batch_sizes(DEFAULT_PARETO_WORKLOADS, max_batch_size=64)
    assert capped == [1, 4, 8, 16, 32, 64]


@pytest.mark.cpu_only
def test_compute_proxy_metrics_decode_and_prefill() -> None:
    dec = {"kind": "decode", "batch_size": 64, "ctx_len": 0}
    m_dec = compute_proxy_metrics(dec, step_ms=10.0, world_size=4)
    assert m_dec["proxy_tps_per_user"] == 100.0
    assert m_dec["proxy_tps_per_gpu"] == 1600.0
    assert m_dec["proxy_ctx_tok_s_per_gpu"] is None

    ctx = {"kind": "prefill", "batch_size": 1, "ctx_len": 12288}
    m_ctx = compute_proxy_metrics(ctx, step_ms=100.0, world_size=4)
    assert m_ctx["proxy_tps_per_user"] is None
    assert m_ctx["proxy_ctx_tok_s_per_gpu"] == 30720.0


@pytest.mark.cpu_only
def test_module_bucket_classification_and_aggregation() -> None:
    assert classify_submodule_bucket("self_attn", "CSA2Attention") == "attention"
    assert classify_submodule_bucket("kda_layer", "KimiDeltaAttention") == "recurrent_kda"
    assert classify_submodule_bucket("mlp", "ConfigurableMoE") == "moe"
    assert classify_submodule_bucket("engram_gate", "EngramModule") == "engram"
    assert classify_submodule_bucket("input_layernorm", "RMSNorm") == "residual_norm_comm"

    agg = aggregate_module_breakdown_ms({"self_attn": 12.5, "mla": 7.5, "fused_moe": 35.0})
    assert agg == {"attention": 20.0, "moe": 35.0}


@pytest.mark.cpu_only
def test_validate_pareto_payload_strict_workloads_and_probes() -> None:
    # Valid payloads for both probe-capable (dsv41) and native-step (glm53) models pass.
    validate_pareto_payload(_valid_payload("dsv41"), MODEL_SPECS["dsv41"])
    validate_pareto_payload(_valid_payload("glm53"), MODEL_SPECS["glm53"])

    # Failing a single required workload (e.g. ctx_12k ERROR) must fail validation.
    bad_err = _valid_payload("dsv41")
    for c in bad_err["cases"]:
        if c["id"] == "ctx_12k":
            c["status"] = "ERROR"
            c["error"] = "OOM"
    with pytest.raises(AssertionError, match="ctx_12k"):
        validate_pareto_payload(bad_err, MODEL_SPECS["dsv41"])

    # Missing probe output on a probe-capable model must fail validation.
    bad_probe = _valid_payload("dsv41")
    for c in bad_probe["cases"]:
        if c["id"] == "ctx_4k":
            c["probed"] = None
    with pytest.raises(AssertionError, match="missing probed"):
        validate_pareto_payload(bad_probe, MODEL_SPECS["dsv41"])

    # Unknown module bucket name must fail validation.
    bad_bucket = _valid_payload("dsv41")
    for c in bad_bucket["cases"]:
        if c["id"] == "ctx_4k":
            c["probed"]["probe"]["module_breakdown_ms"] = {"bogus_bucket": 1.0}
    with pytest.raises(AssertionError, match="unknown module bucket"):
        validate_pareto_payload(bad_bucket, MODEL_SPECS["dsv41"])


@pytest.mark.parametrize("has_draft_cache", [False, True])
@pytest.mark.cpu_only
def test_allocate_workload_batch_cleanup_on_none_allocation(
    monkeypatch: pytest.MonkeyPatch,
    has_draft_cache: bool,
) -> None:
    """Verify None returns from KV allocation preserve RuntimeError and free partial requests."""
    llm_req_mod = types.ModuleType("tensorrt_llm._torch.pyexecutor.llm_request")
    setattr(llm_req_mod, "LlmRequestState", types.SimpleNamespace(CONTEXT_INIT="CONTEXT_INIT"))

    class _FakeScheduledRequests:
        def __init__(self) -> None:
            self.context_requests: list = []
            self.generation_requests: list = []

        def append_context_request(self, req: object) -> None:
            self.context_requests.append(req)

    sched_mod = types.ModuleType("tensorrt_llm._torch.pyexecutor.scheduler")
    setattr(sched_mod, "ScheduledRequests", _FakeScheduledRequests)

    for name, mod in (
        ("tensorrt_llm", types.ModuleType("tensorrt_llm")),
        ("tensorrt_llm._torch", types.ModuleType("tensorrt_llm._torch")),
        ("tensorrt_llm._torch.pyexecutor", types.ModuleType("tensorrt_llm._torch.pyexecutor")),
        ("tensorrt_llm._torch.pyexecutor.llm_request", llm_req_mod),
        ("tensorrt_llm._torch.pyexecutor.scheduler", sched_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    class _FakeFactory:
        _config = types.SimpleNamespace(
            spec_config=None,
            max_draft_loop_tokens=0,
            use_mrope=False,
            max_beam_width=1,
        )

        def _dummy_request_kwargs(self, _rm: object, _n: int) -> dict:
            return {}

        def finish_cuda_graph_warmup_request(
            self, batch: object, _rm: object, _bs: int, draft_len: int = 0
        ) -> object:
            return batch

        @contextlib.contextmanager
        def release_batch_context(self, batch: object, _rm: object):
            yield batch

    class _FakeKvManager:
        def __init__(self, responses: list) -> None:
            self._responses = iter(responses)
            self.freed: list = []
            self.calls: list[dict] = []

        def add_dummy_requests(self, *_args, **_kwargs):
            self.calls.append(dict(_kwargs))
            return next(self._responses)

        def free_resources(self, req: object) -> None:
            self.freed.append(req)

    factory = _FakeFactory()
    draft_kv = _FakeKvManager([]) if has_draft_cache else None
    if has_draft_cache:
        factory._config.spec_config = object()
        speculative = types.ModuleType("tensorrt_llm._torch.speculative")
        setattr(speculative, "get_draft_request_manager", lambda _cfg, _rm: draft_kv)
        monkeypatch.setitem(sys.modules, speculative.__name__, speculative)
    model_engine = types.SimpleNamespace(_runner=types.SimpleNamespace(_dummy_requests=factory))
    mixed_workload = {
        "id": "mix_test",
        "kind": "mixed",
        "batch_size": 2,
        "kv_len": 16,
        "ctx_len": 8,
    }

    # Case 1: context allocation returns None -> RuntimeError preserved, nothing freed.
    kv_ctx_fail = _FakeKvManager([None])
    with pytest.raises(RuntimeError, match="KV cache allocation failed for context mix_test"):
        with _allocate_workload_batch(
            workload=mixed_workload,
            model_engine=model_engine,
            resource_manager=object(),
            kv_cache_manager=kv_ctx_fail,
            vocab_size=32000,
            req_id_base=100,
        ):
            pass
    assert kv_ctx_fail.freed == []

    # Case 2: context succeeds, decode allocation returns None -> RuntimeError preserved and
    # allocated context request is cleaned up via free_resources.
    ctx_req = types.SimpleNamespace()
    kv_gen_fail = _FakeKvManager([[ctx_req], None])
    with pytest.raises(RuntimeError, match="KV cache allocation failed for decode mix_test"):
        with _allocate_workload_batch(
            workload=mixed_workload,
            model_engine=model_engine,
            resource_manager=object(),
            kv_cache_manager=kv_gen_fail,
            vocab_size=32000,
            req_id_base=200,
        ):
            pass
    assert kv_gen_fail.freed == [ctx_req]
    assert all(call["draft_kv_cache_manager"] is draft_kv for call in kv_gen_fail.calls)
    if draft_kv is not None:
        assert draft_kv.freed == [ctx_req]
    assert all("materialize_history" not in call for call in kv_gen_fail.calls)
    assert MODEL_SPECS["dsv41"].default_kv_max_tokens >= 2_500_000


@pytest.mark.cpu_only
@pytest.mark.parametrize("model_key", ["qwen4_35b", "dsv41", "kimi31"])
def test_pareto_sparse_attention_kwargs(
    model_key: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _SparseAttentionConfig:
        def __init__(self, *, indexer_k_dtype: str) -> None:
            self.indexer_k_dtype = indexer_k_dtype

    llmapi = types.ModuleType("tensorrt_llm.llmapi")
    setattr(llmapi, "DeepSeekSparseAttentionConfig", _SparseAttentionConfig)
    monkeypatch.setitem(sys.modules, llmapi.__name__, llmapi)

    spec = MODEL_SPECS[model_key]
    kwargs = _build_llm_args_kwargs(
        spec,
        model_path=tmp_path,
        tp_size=spec.default_tp,
        ep_size=spec.default_ep,
        cuda_graph_batch_sizes=[1],
        kv_max_tokens=spec.default_kv_max_tokens,
    )
    if model_key == "qwen4_35b":
        assert "sparse_attention_config" not in kwargs
    elif model_key == "dsv41":
        assert kwargs["sparse_attention_config"] == {
            "algorithm": "csa2",
            "enable_heuristic_topk": True,
        }
    else:
        config = kwargs["sparse_attention_config"]
        assert isinstance(config, _SparseAttentionConfig)
        assert config.indexer_k_dtype == "fp8"


@pytest.mark.cpu_only
def test_detect_total_layers_and_select_workloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    top_dir = tmp_path / "top"
    top_dir.mkdir()
    (top_dir / "config.json").write_text('{"num_hidden_layers": 88}', encoding="utf-8")
    assert detect_total_layers(top_dir, 40) == 88

    nested_dir = tmp_path / "nested"
    nested_dir.mkdir()
    (nested_dir / "config.json").write_text(
        '{"text_config": {"num_hidden_layers": 64}}', encoding="utf-8"
    )
    assert detect_total_layers(nested_dir, 40) == 64
    assert detect_total_layers(tmp_path / "missing", 52) == 52

    beam_workloads = select_workloads(None, MODEL_SPECS["beam"])
    beam_ids = [w["id"] for w in beam_workloads]
    assert "ctx_4k" in beam_ids
    assert "ctx_12k" not in beam_ids
    assert "chunk_4k_kv8k" not in beam_ids
    assert "mixed_2k_b32_kv4k" not in beam_ids

    monkeypatch.setenv("LLM_MODELS_ROOT", str(tmp_path))
    monkeypatch.setenv("TRTLLM_TEST_TARGET_RELATIVE_PATH", "custom/beam-ckpt")
    assert resolve_model_path(MODEL_SPECS["beam"]) == tmp_path / "custom/beam-ckpt"


@pytest.mark.cpu_only
def test_qa_lwb_module_perf_yaml_schema() -> None:
    assert QA_TEST_LIST.exists(), f"Missing QA test list: {QA_TEST_LIST}"
    data = yaml.safe_load(QA_TEST_LIST.read_text(encoding="utf-8"))
    assert "llm_lwb_module_perf" in data
    blocks = data["llm_lwb_module_perf"]
    assert len(blocks) >= 4
    known_case_ids = {p.id for p in PARETO_CASES}
    for block in blocks:
        assert "condition" in block and "tests" in block
        assert len(block["tests"]) >= 1
        for entry in block["tests"]:
            test_node = entry.split()[0]
            assert "[" in test_node and test_node.endswith("]"), f"Bad test node: {test_node}"
            case_id = test_node.split("[", 1)[1][:-1]
            assert case_id in known_case_ids, f"Unknown PARETO_CASES id in QA YAML: {case_id}"
    assert set(MODEL_SPECS.keys()) >= {
        "glm53",
        "glm53_fp8",
        "dsv41",
        "kimi31",
        "muse_spark",
        "mistral_large4",
        "qwen4_35b",
        "inkling2",
        "beam",
        "nemotron3_super",
        "nemotron3_ultra",
        "nemotron3_nano_30b",
        "nemotron3_nano_4b",
        "nemotron3_nano_omni",
        "nemotron35_lightning",
    }

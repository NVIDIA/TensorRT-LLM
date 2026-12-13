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
"""CPU-only tests for the GLM5-Next production MoE recipe (``impl=v2_module``).

The production ``Checkpoint`` (pure torch) is imported from its source file and the
production ``layers/ffn.py`` loader, weight dataclasses and ``MoeLayer`` are executed
from their source against fake kernels, so these tests catch the recipe drifting from
the production loader keys, the ``MoeLayer`` constructor and the ``partial`` /
``router_logits`` methods it calls, without CUDA or an installed TensorRT-LLM.
"""

from __future__ import annotations
import __future__

import ast
import csv
import importlib.util
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
from moduleperf.adapters.base import InputPack, ModuleAdapterSkip, ModuleHandle
from moduleperf.adapters.moe_faked import MoeV2FakedAdapter
from moduleperf.adapters.moe_module import MoeV2ModuleAdapter
from moduleperf.recipes import subgraph
from moduleperf.recipes.faked import _paired_moe
from moduleperf.recipes.faked import glm5_next_moe as faked
from moduleperf.recipes.production import glm5_next_moe as recipe

torch = pytest.importorskip("torch", reason="moduleperf recipe construction requires CPU torch")

pytestmark = pytest.mark.cpu_only

_REPO = Path(__file__).resolve().parents[4]
_TARGET = _REPO / recipe._TARGET
_CASES = Path(__file__).resolve().parents[1] / "cases"
_CSV = _CASES / "smoke_moe_module.csv"
_FFN_NAMES = ("GatedWeights", "MoeWeights", "_load_gated", "load_moe", "MoeLayer")


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _module_rows() -> list[dict[str, str]]:
    return [r for r in _rows(_CSV) if r["recipe"] == "glm5_next_moe_module"]


def _row(**updates: str) -> dict[str, str]:
    row = dict(_module_rows()[0])
    row.update(updates)
    return row


def _case(**updates: str):
    return MoeV2ModuleAdapter().validate_row(_row(**updates))


def _small_geometry(monkeypatch) -> recipe.Glm5NextMoeGeometry:
    geometry = recipe.Glm5NextMoeGeometry(
        key="glm_cpu_h256_i2048_e4_k2",
        hidden_size=256,
        intermediate_size=2048,
        num_experts=4,
        top_k=2,
        routed_scaling_factor=2.5,
        swiglu_limit=10.0,
        max_num_tokens=64,
        geometry_source="CPU regression geometry",
    )
    monkeypatch.setitem(recipe.GEOMETRIES, geometry.key, geometry)
    return geometry


def _load_checkpoint_module() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(
        "_glm5_next_checkpoint", _TARGET / "checkpoint.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _production_ffn(checkpoint: types.ModuleType, calls: list, monkeypatch) -> types.ModuleType:
    """``layers/ffn.py``'s loader, weights and ``MoeLayer`` run against recording fakes."""

    def dsv3_router_gemm(x, weight_t, bias, dtype):
        calls.append(("router", x))
        return (x.float() @ weight_t.float()).to(dtype)

    def decode_moe(x, logits, bias, scaling, limit, w31, s31, w2, s2, *shared):
        calls.append(("decode", x, logits, bias, scaling, limit, w31, s31, w2, s2, *shared))
        return x + logits.sum() + bias.sum()

    def fp8_quantize_1x128(x):
        calls.append(("quantize", x))
        return x.to(torch.float8_e4m3fn), torch.ones(x.shape[0], x.shape[1] // 128)

    def fp8_block_scale_moe_runner(*args, **kwargs):
        calls.append(("runner", args, kwargs))
        return torch.zeros(args[2].shape, dtype=torch.bfloat16)

    def gated_from_fp8(w, x_fp8, x_scale, limit):
        calls.append(("shared", w, x_fp8, x_scale, limit))
        return torch.ones(x_fp8.shape, dtype=torch.bfloat16)

    module = types.ModuleType(recipe._FFN_MODULE)
    module.__dict__.update(
        torch=torch,
        dataclass=dataclass,
        AutoTuner=SimpleNamespace(get=lambda: SimpleNamespace()),
        BLOCK=checkpoint.BLOCK,
        Checkpoint=checkpoint.Checkpoint,
        cols=checkpoint.cols,
        rows=checkpoint.rows,
        share=checkpoint.share,
        DECODE_MOE_ROWS=recipe.DECODE_MOE_ROWS,
        ROUTING_DEEPSEEK_V3=2,
        decode_moe=decode_moe,
        dsv3_router_gemm=dsv3_router_gemm,
        fp8_quantize_1x128=fp8_quantize_1x128,
        fp8_block_scale_moe_runner=fp8_block_scale_moe_runner,
        _gated_from_fp8=gated_from_fp8,
    )
    monkeypatch.setitem(sys.modules, module.__name__, module)
    tree = ast.parse((_TARGET / "layers/ffn.py").read_text())
    nodes = [
        node
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in _FFN_NAMES
    ]
    assert sorted(node.name for node in nodes) == sorted(_FFN_NAMES)
    code = compile(
        ast.Module(body=nodes, type_ignores=[]),
        str(_TARGET / "layers/ffn.py"),
        "exec",
        flags=__future__.annotations.compiler_flag,
        dont_inherit=True,
    )
    exec(code, module.__dict__)  # noqa: S102 - production source under test
    return module


@pytest.fixture
def production(monkeypatch):
    """Fake production package: real ``Checkpoint`` and ``ffn.py`` code, fake kernels."""
    geometry = _small_geometry(monkeypatch)
    calls: list = []
    checkpoint = _load_checkpoint_module()
    ffn = _production_ffn(checkpoint, calls, monkeypatch)
    from_config_calls: list = []

    def from_config(text, mapping, mtp, max_num_tokens):
        from_config_calls.append((text, mapping, mtp, max_num_tokens))
        return SimpleNamespace(
            hidden=text.hidden_size,
            num_experts=text.n_routed_experts,
            top_k=text.num_experts_per_tok,
            moe_intermediate=text.moe_intermediate_size,
            moe_intermediate_local=text.moe_intermediate_size // mapping.tp_size,
            routed_scaling=text.routed_scaling_factor,
            swiglu_limit=text.swiglu_limit,
            max_num_tokens=max_num_tokens,
            tp_size=mapping.tp_size,
            tp_rank=mapping.tp_rank,
            schedule=SimpleNamespace(mlp=("dense", "sparse")),
            layer_prefix=lambda i: f"model.language_model.layers.{i}.",
        )

    mappings: list = []

    class Mapping:
        def __init__(self, *, world_size, rank, gpus_per_node, tp_size):
            mappings.append((world_size, rank, gpus_per_node, tp_size))
            self.tp_size, self.tp_rank = tp_size, rank % tp_size

    text = SimpleNamespace(
        hidden_size=geometry.hidden_size,
        n_routed_experts=geometry.num_experts,
        num_experts_per_tok=geometry.top_k,
        moe_intermediate_size=geometry.intermediate_size,
        routed_scaling_factor=geometry.routed_scaling_factor,
        swiglu_limit=geometry.swiglu_limit,
    )
    modules = {
        recipe._FFN_MODULE: ffn,
        recipe._CHECKPOINT_MODULE: checkpoint,
        recipe._DIMS_MODULE: SimpleNamespace(Dims=SimpleNamespace(from_config=from_config)),
        recipe._SCHEDULE_MODULE: SimpleNamespace(DENSE_MLP="dense"),
        "tensorrt_llm": types.ModuleType("tensorrt_llm"),
        "tensorrt_llm.mapping": SimpleNamespace(Mapping=Mapping),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(recipe, "resolve_config_path", lambda: "/models/GLM-5.3-Flash/config.json")
    monkeypatch.setattr(recipe, "load_text_config", lambda path: text)
    return SimpleNamespace(
        geometry=geometry,
        calls=calls,
        ffn=ffn,
        text=text,
        from_config_calls=from_config_calls,
        mappings=mappings,
    )


def _build(geometry, *, rank=0, num_tokens="4", **updates):
    case = _case(model=geometry.key, num_tokens=num_tokens, **updates)
    ctx = SimpleNamespace(rank=rank, world_size=case.world_size, random_seed=0, device="cpu")
    run = SimpleNamespace(case=case, candidate_id="cpu-candidate")
    handle = recipe.build(run, ctx)
    return case, run, ctx, handle


def test_production_recipe_is_registered_as_v2_module():
    registered = subgraph.get_recipe("moe", recipe.RECIPE_NAME)
    assert registered is recipe.RECIPE
    assert registered.impl == "v2_module"
    assert registered.module == "moe"
    assert registered.stages == ("router", "experts")
    assert registered.weight_semantics == "production_loader_synthetic"
    assert recipe.RECIPE_NAME in subgraph.recipes(module="moe")


def test_production_csv_row_runs_on_four_real_ranks():
    (row,) = _module_rows()
    assert row["case_id"] == "moe__glm5_next_router_experts_fp8__tp4_rank0_t4__moe_module__time"
    assert (row["impl"], row["recipe"]) == ("v2_module", recipe.RECIPE_NAME)
    assert (row["world_size"], row["simulated_parallel"]) == ("4", "false")
    assert {
        k: row[k] for k in ("model", "num_tokens", "moe_ep_size", "moe_tp_size", "quant", "dtype")
    } == {
        "model": "glm_5_3_flash",
        "num_tokens": "4",
        "moe_ep_size": "1",
        "moe_tp_size": "4",
        "quant": "FP8_BLOCK_SCALES",
        "dtype": "bfloat16",
    }
    assert (row["warmup"], row["iters"]) == ("3", "12")


def test_production_row_specializes_to_tp4_decode_moe():
    case = _case()
    assert case.world_size == 4
    assert case.config["backend"] == recipe.RECIPE_NAME
    assert case.config["experts_path"] == "decode_moe"
    assert case.config["local_intermediate_size"] == 512
    assert case.config["local_num_experts"] == 288
    assert (case.config["routed_scaling_factor"], case.config["swiglu_limit"]) == (2.5, 10.0)
    assert case.workload["hidden_size"] == 4096
    assert case.workload["intermediate_size"] == 2048
    assert (case.workload["num_experts"], case.workload["top_k"]) == (288, 8)
    assert case.provenance["chain"]["production"].endswith("layers.ffn.MoeLayer.partial")


@pytest.mark.parametrize(
    ("updates", "match"),
    [
        ({"moe_tp_size": "2", "world_size": "2"}, "I_local 512"),
        ({"moe_ep_size": "4", "moe_tp_size": "1"}, "moe_ep_size must be 1"),
        ({"routing_mode": "uniform_random"}, "routing_mode=native"),
        ({"per_rank_num_tokens": "[4, 4, 4, 8]", "num_tokens": "5"}, "different MoeLayer.partial"),
    ],
)
def test_production_row_rejects_unsupported_geometry(updates, match):
    with pytest.raises(ValueError, match=match):
        _case(**updates)


def test_runner_path_needs_no_decode_geometry():
    case = _case(moe_tp_size="2", world_size="2", num_tokens="8")
    assert case.config["experts_path"] == "fp8_block_scale_moe_runner"
    assert case.config["local_intermediate_size"] == 1024


def test_build_feeds_synthetic_checkpoint_through_production_loader(production):
    geometry = production.geometry
    case, _, _, handle = _build(geometry, rank=2)
    layer = handle.module["layer"]
    assert isinstance(layer, production.ffn.MoeLayer)
    assert production.mappings == [(4, 2, 4, 4)]
    ((text, mapping, mtp, max_tokens),) = production.from_config_calls
    assert (text, mtp, max_tokens) == (production.text, False, geometry.max_num_tokens)
    assert layer.layer_idx == 1
    assert (layer.inter_local, layer.num_experts, layer.top_k) == (512, 4, 2)

    full = recipe.synthetic_moe_checkpoint(
        "model.language_model.layers.1.mlp.",
        hidden=geometry.hidden_size,
        inter=geometry.intermediate_size,
        num_experts=geometry.num_experts,
        seed=handle.state["weight_seed"],
        device="cpu",
    )
    rows, blocks = slice(1024, 1536), slice(8, 12)

    def read(key, cut=(slice(None),)):
        return full[f"model.language_model.layers.1.mlp.{key}"][cut].float()

    w = layer.w
    torch.testing.assert_close(w.w31[1, :512].float(), read("experts.1.up_proj.weight", (rows,)))
    torch.testing.assert_close(w.w31[1, 512:].float(), read("experts.1.gate_proj.weight", (rows,)))
    torch.testing.assert_close(
        w.s31[3, 4:], read("experts.3.gate_proj.weight_scale_inv", (blocks,))
    )
    torch.testing.assert_close(
        w.w2[0].float(), read("experts.0.down_proj.weight", (slice(None), rows))
    )
    torch.testing.assert_close(w.router.float(), read("gate.weight"))
    up, gate = w.shared_decode[0].chunk(2)
    torch.testing.assert_close(up.float(), read("shared_experts.up_proj.weight", (rows,)))
    torch.testing.assert_close(gate.float(), read("shared_experts.gate_proj.weight", (rows,)))
    assert handle.introspection["weight_provenance"]["weight_semantics"] == (
        "production_loader_synthetic"
    )
    assert handle.introspection["actual_config"]["tp_rank"] == 2


def test_build_rejects_config_that_differs_from_the_geometry(production):
    production.text.n_routed_experts = 8
    with pytest.raises(ValueError, match="num_experts"):
        _build(production.geometry)


def test_chain_and_stages_call_production_partial_on_decode_path(production):
    _, run, ctx, handle = _build(production.geometry)
    inputs = recipe.make_inputs(run, handle, ctx)
    assert inputs.tensors["x"].shape == (4, production.geometry.hidden_size)
    assert inputs.metadata["experts_path"] == "decode_moe"
    calls = production.calls

    out = recipe.chain(handle, inputs)()
    assert [c[0] for c in calls] == ["router", "decode"]
    chain_decode = calls[-1]
    calls.clear()

    router, experts = recipe.stages(handle, inputs)
    assert (router.name, experts.name) == ("router", "experts")
    assert [c[0] for c in calls] == ["router", "decode"]
    staged_logits = calls[0]
    calls.clear()

    router.call()
    assert [c[0] for c in calls] == ["router"]
    calls.clear()
    torch.testing.assert_close(experts.call(), out)
    assert [c[0] for c in calls] == ["decode"]
    stage_decode = calls[0]
    torch.testing.assert_close(stage_decode[2], chain_decode[2])
    assert staged_logits[1] is not None
    w = handle.module["layer"].w
    assert stage_decode[6] is w.w31 and stage_decode[-4] is w.shared_decode[0]


def test_stages_use_production_runner_path_above_decode_rows(production):
    _, run, ctx, handle = _build(
        production.geometry, num_tokens="8", moe_tp_size="2", world_size="2"
    )
    inputs = recipe.make_inputs(run, handle, ctx)
    calls = production.calls
    recipe.chain(handle, inputs)()
    assert [c[0] for c in calls] == ["router", "quantize", "runner", "shared"]
    calls.clear()
    _, experts = recipe.stages(handle, inputs)
    calls.clear()
    experts.call()
    assert [c[0] for c in calls] == ["quantize", "runner", "shared"]
    runner_args = calls[1][1]
    assert runner_args[13] == 1024 and runner_args[14] == 0


def test_stages_fail_loudly_when_partial_stops_using_router_logits(production, monkeypatch):
    _, run, ctx, handle = _build(production.geometry)
    inputs = recipe.make_inputs(run, handle, ctx)

    def partial(self, x):
        return x

    monkeypatch.setattr(production.ffn.MoeLayer, "partial", partial)
    with pytest.raises(RuntimeError, match="router_logits once"):
        recipe.stages(handle, inputs)


def test_adapter_builds_and_chains_the_production_module(production):
    adapter = MoeV2ModuleAdapter()
    case = _case(model=production.geometry.key)
    run = SimpleNamespace(case=case, candidate_id="cpu-candidate")
    ctx = SimpleNamespace(rank=0, world_size=4, random_seed=0, device="cpu")
    handle = adapter.build(run, ctx)
    assert isinstance(handle, ModuleHandle)
    inputs = adapter.make_inputs(run, handle, ctx)
    assert isinstance(inputs, InputPack)
    adapter.run(handle, inputs)()
    assert [c[0] for c in production.calls] == ["router", "decode"]


def test_config_path_override_and_missing(monkeypatch, tmp_path):
    config = tmp_path / "config.json"
    config.write_text("{}")
    monkeypatch.setenv(recipe.CONFIG_ENV, str(config))
    assert recipe.resolve_config_path() == str(config)
    monkeypatch.setenv(recipe.CONFIG_ENV, str(tmp_path / "missing.json"))
    with pytest.raises(FileNotFoundError, match=recipe.CONFIG_ENV):
        recipe.resolve_config_path()


def test_text_config_reads_release_text_config_fields(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(
        '{"architectures": ["Glm5NextForConditionalGeneration"], "text_config": '
        '{"hidden_size": 4096, "layer_types": ["linear_attention", "deepseek_sparse_attention"]}}'
    )
    text = recipe.load_text_config(str(config))
    assert text.hidden_size == 4096
    assert text.layer_types == ["linear_attention", "deepseek_sparse_attention"]


_FAKED_CSV = _CASES / "faked" / "glm5_next_moe.csv"


@pytest.mark.parametrize(("pattern", "distinct"), [("balanced", 32), ("hotspot", 8)])
def test_faked_moe_csv_matches_the_production_fixture(pattern: str, distinct: int) -> None:
    adapter = MoeV2FakedAdapter()
    row = next(row for row in _rows(_FAKED_CSV) if row["expert_pattern"] == pattern)
    native = _row()
    varied = {
        "case_id",
        "priority_group",
        "impl",
        "recipe",
        "routing_mode",
        "comm_pattern",
        "expert_pattern",
        "notes",
    }
    assert {k: v for k, v in row.items() if k not in varied} == {
        k: v for k, v in native.items() if k not in varied
    }
    case = adapter.validate_row(row)
    (run,) = adapter.expand(case)
    (anchor,) = MoeV2ModuleAdapter().expand(_case())
    assert _paired_moe.production_run(run, recipe).candidate_id == anchor.candidate_id
    assert subgraph.get_recipe("moe", case.recipe) == faked.RECIPE
    assert faked.RECIPE.stages == recipe.RECIPE.stages
    ids, routing = faked.materialize_routing(case)
    assert len(ids) == 4 and all(len(set(row)) == 8 for row in ids)
    assert sum(routing["expert_histogram"]) == 32
    assert routing["distinct_experts_per_rank"] == distinct


@pytest.mark.parametrize("pattern", ["balanced", "hotspot"])
def test_forced_logits_reach_production_fused_partial_and_expert_stage(
    production, pattern: str
) -> None:
    adapter = MoeV2FakedAdapter()
    geometry = production.geometry
    row = next(row for row in _rows(_FAKED_CSV) if row["expert_pattern"] == pattern)
    case = adapter.validate_row({**row, "model": geometry.key})
    (run,) = adapter.expand(case)
    (anchor,) = MoeV2ModuleAdapter().expand(_case(model=geometry.key))
    ctx = SimpleNamespace(rank=2, world_size=4, random_seed=79, device="cpu")
    handle = adapter.build(run, ctx)
    inputs = adapter.make_inputs(run, handle, ctx)
    native_inputs = recipe.make_inputs(anchor, handle, ctx)
    assert handle.introspection["actual_config"]["tp_rank"] == 2
    assert handle.introspection["actual_config"]["weight_seed"] == recipe._stable_seed(
        "moduleperf-weight", anchor.candidate_id, ctx.random_seed, "glm5_next"
    )
    assert inputs.seed == native_inputs.seed
    torch.testing.assert_close(inputs.tensors["x"], native_inputs.tensors["x"])

    actual_output = adapter.run(handle, inputs)()
    assert [call[0] for call in production.calls] == ["router", "decode"]
    _, x, logits, bias, scale, _limit, w31, _s31, _w2, _s2, *shared = production.calls[-1]
    weights = handle.module["layer"].w
    assert x.data_ptr() == inputs.tensors["x"].data_ptr()
    assert w31 is weights.w31 and bias is weights.bias and shared[0] is weights.shared_decode[0]
    assert logits is inputs.tensors["forced_logits"]
    # Use the fused consumer's score rule: the original bias must not change the selected set.
    score = 0.5 * torch.tanh(0.5 * logits) + 0.5
    effective = (score + bias).topk(geometry.top_k, dim=1).indices
    expected, _ = faked.materialize_routing(case)
    assert [sorted(row) for row in effective.tolist()] == [sorted(row) for row in expected]
    selected = score.gather(1, effective)
    torch.testing.assert_close(
        scale * selected / selected.sum(-1, keepdim=True),
        torch.full_like(selected, 2.5 / geometry.top_k),
    )

    router, experts = adapter.stage_callables(handle, inputs)
    production.calls.clear()
    router.call()
    assert [call[0] for call in production.calls] == ["router"]
    production.calls.clear()
    torch.testing.assert_close(experts.call(), actual_output)
    assert [call[0] for call in production.calls] == ["decode"]
    assert production.calls[0][2] is logits
    production.calls.clear()
    recipe.chain(handle, native_inputs)()
    assert production.calls[-1][2] is not logits


def test_faked_moe_rejects_router_drift_but_skips_absent_target(
    production, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = MoeV2FakedAdapter()
    (row, _) = _rows(_FAKED_CSV)
    (run,) = adapter.expand(adapter.validate_row(row))
    ctx = SimpleNamespace(rank=0, world_size=4)
    monkeypatch.setattr(production.ffn, "DECODE_MOE_ROWS", 3)
    with pytest.raises(RuntimeError, match="CompositionMismatch.*fused TP4 decode"):
        adapter.build(run, ctx)

    import_module = _paired_moe.importlib.import_module

    def absent(path: str) -> types.ModuleType:
        if path == recipe._FFN_MODULE:
            raise ModuleNotFoundError(name=path)
        return import_module(path)

    monkeypatch.setattr(_paired_moe.importlib, "import_module", absent)
    with pytest.raises(ModuleAdapterSkip, match="version_incompatible:ModuleNotFoundError"):
        adapter.build(run, ctx)

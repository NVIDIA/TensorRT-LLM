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

"""CPU tests of the ``ergo_moe_module`` production recipe (``impl=v2_module``)."""

from __future__ import annotations

import ast
import csv
from pathlib import Path
from types import SimpleNamespace

import pytest
from moduleperf.adapters.base import InputPack, ModuleHandle
from moduleperf.adapters.moe_module import MoeV2ModuleAdapter
from moduleperf.recipes import subgraph
from moduleperf.recipes.production import ergo_moe as recipe
from moduleperf.runner.report import registered_stages

pytestmark = pytest.mark.cpu_only

_REPO = Path(__file__).resolve().parents[4]
CSV_PATH = Path(__file__).resolve().parents[1] / "cases" / "smoke_moe_module.csv"


def _module_defined_names(path: str) -> set[str]:
    file = _REPO / path
    if not file.is_file():
        pytest.skip(f"{path} is not present")
    tree = ast.parse(file.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                names.add(alias.asname or alias.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def _rows() -> list[dict[str, str]]:
    with CSV_PATH.open(newline="") as handle:
        return [r for r in csv.DictReader(handle) if r["recipe"] == "ergo_moe_module"]


def _row(**overrides: str) -> dict[str, str]:
    row = dict(next(r for r in _rows() if "ergo_router_experts" in r["case_id"]))
    row.update(overrides)
    return row


def test_header_matches_moe_schema():
    from moduleperf.specs import MOE_CSV_COLUMNS

    with CSV_PATH.open(newline="") as handle:
        assert tuple(next(csv.reader(handle))) == tuple(MOE_CSV_COLUMNS)


def test_recipe_is_discovered_as_v2_module():
    assert subgraph.get_recipe("moe", "ergo_moe_module") is recipe.RECIPE
    assert subgraph.recipes("moe")["ergo_moe_module"] is recipe.RECIPE
    assert recipe.RECIPE.impl == "v2_module"
    assert recipe.RECIPE.model_core == "ergo"
    assert recipe.RECIPE.weight_semantics == "production_loader_synthetic"
    assert recipe.RECIPE.stages == (
        "shared",
        "router_logits",
        "router",
        "experts",
        "allreduce",
        "join",
    )
    assert "ergo/weights.py:MODEL_WEIGHTS.load" in recipe.RECIPE.weight_layout_source
    assert "core.py:LayerTarget._moe_feed_forward" in recipe.RECIPE.weight_layout_source


def test_case_row_specializes_to_the_tp4_production_core():
    case = MoeV2ModuleAdapter().validate_row(_row())
    assert case.impl == "v2_module" and case.world_size == 4
    assert case.config["local_num_experts"] == 64
    assert case.config["moe_ep_size"] == 4 and case.config["moe_tp_size"] == 1
    assert case.workload["num_tokens"] == 64
    assert case.workload["hidden_size"] == 8192
    assert case.workload["num_experts"] == 256 and case.workload["top_k"] == 8
    assert case.timing["mode"] == "eager"
    assert registered_stages(case) == list(recipe.STAGES)
    chain = case.provenance["chain"]
    assert chain["production_method"].endswith("LayerTarget._moe_feed_forward")
    assert chain["includes_shared_expert"] is True and chain["includes_tp_allreduce"] is True
    assert case.provenance["recipe"]["weight_semantics"] == "production_loader_synthetic"


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"world_size": "8", "moe_ep_size": "8"}, "world_size=4"),
        ({"moe_ep_size": "2", "moe_tp_size": "2"}, "moe_tp_size must be 1"),
        ({"cuda_graph": "true"}, "eagerly"),
        ({"routing_mode": "uniform"}, "routing_mode=native"),
        ({"model": "other"}, "serves model"),
        ({"per_rank_num_tokens": "[64, 64, 64, 64]"}, "per_rank_num_tokens"),
    ],
    ids=["world_size", "moe_tp", "cuda_graph", "routing", "model", "per_rank_tokens"],
)
def test_validate_rejects_non_production_geometry(overrides, match):
    with pytest.raises(ValueError, match=match):
        MoeV2ModuleAdapter().validate_row(_row(**overrides))


def test_config_fields_state_production_schedule():
    cfg = recipe.config_fields()
    assert cfg["hidden_size"] == 8192
    assert cfg["num_attention_heads"] == 64
    assert cfg["num_key_value_heads"] == 8
    assert cfg["head_dim"] == 128
    assert cfg["num_hidden_layers"] == 2
    assert cfg["num_dense_blocks"] == 1
    assert cfg["num_experts"] == 256
    assert cfg["num_experts_per_tok"] == 8
    assert cfg["moe_intermediate_size"] == 4096
    assert cfg["shared_intermediate_size"] == 8192
    assert cfg["first_dense_intermediate_size"] == 32768
    assert cfg["moe_routed_scaling_factor"] == 2.8284271247461903


def test_checkpoint_shapes_cover_the_moe_layer():
    cfg = SimpleNamespace(**recipe.config_fields())
    shapes = recipe._checkpoint_shapes(cfg)
    h, experts, inter = 8192, 256, 4096
    # The router is stored [in, out] ([H, E]) and transposed by the production loader.
    assert shapes["layers.1.feed_forward.gate_kernel"] == ((h, experts), "bf16")
    assert shapes["layers.1.feed_forward.router_bias"] == ((experts,), "fp32")
    # The routed experts are the full [num_experts, ...] stacks (the loader slices the EP window).
    assert shapes["layers.1.feed_forward.up_proj"] == ((experts, inter, h // 2), "u8")
    assert shapes["layers.1.feed_forward.up_proj_scale"] == ((experts, inter, h // 32), "u8")
    assert shapes["layers.1.feed_forward.down_proj"] == ((experts, h, inter // 2), "u8")
    assert shapes["layers.1.feed_forward.down_proj_scale"] == ((experts, h, inter // 32), "u8")
    assert shapes["layers.1.feed_forward.expert_output_norm.scale"] == ((experts, h), "fp32")
    # The shared expert's projections are stored [in, out] and sharded by the loader.
    assert shapes["layers.1.feed_forward.shared_up_proj"] == ((h, 8192), "bf16")
    assert shapes["layers.1.feed_forward.shared_down_proj"] == ((8192, h), "bf16")
    assert shapes["layers.1.feed_forward.shared_expert_output_norm.scale"] == ((h,), "fp32")
    # The dense leading layer carries no expert weights.
    assert "layers.0.feed_forward.up.weight" in shapes
    assert "layers.0.feed_forward.gate_kernel" not in shapes


def test_stage_probes_match_recipe_stages_and_production_symbols(production_source):
    assert not hasattr(recipe, "stages")
    assert tuple(dict.fromkeys(p.stage for p in recipe.STAGE_PROBES)) == recipe.RECIPE.stages
    assert "other" not in recipe.RECIPE.stages
    core_path = recipe._CORE.replace(".", "/") + ".py"
    moe_source = production_source(core_path, "LayerTarget._moe_feed_forward")
    project_source = production_source(core_path, "LayerTarget._project")
    activate_source = production_source(core_path, "LayerTarget._activate")
    core_names = _module_defined_names(core_path)
    combined_source = moe_source + project_source + activate_source
    probes_by_stage: dict[str, list[str]] = {}
    for probe in recipe.STAGE_PROBES:
        root, sep, attr = probe.target.partition(":")
        assert sep == ":" and root and attr
        probes_by_stage.setdefault(probe.stage, []).append(probe.target)
        if root == "handle.state.target":
            assert f"self.{attr}(" in moe_source
        else:
            assert root == recipe._CORE
            assert attr in combined_source
            assert attr in core_names
    assert probes_by_stage["router_logits"] == ["handle.state.target:_router_logits"]
    assert "ergo_mm(" in project_source
    assert "ergo_relu2(" in activate_source
    for symbol in ("ergo_router", "ergo_mxfp4_experts", "ergo_feed_forward_join"):
        assert symbol in moe_source
    assert recipe.STAGE_PROBES[0].call_indices == (0, 1)

    assert production_source(core_path, "PlainDecodeTarget")
    layer_weights_source = production_source(core_path, "LayerWeights")
    layer_weights_cls = ast.parse(layer_weights_source).body[0]
    layer_weights_fields = {
        node.target.id
        for node in getattr(layer_weights_cls, "body", [])
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    }
    assert "owner" in layer_weights_fields
    weights_path = recipe._WEIGHTS.replace(".", "/") + ".py"
    assert "MODEL_WEIGHTS" in _module_defined_names(weights_path)
    modeling_path = recipe._MODELING.replace(".", "/") + ".py"
    assert production_source(modeling_path, "ModelingV2ErgoMxfp4Sm103Default")


def _fake_modeling(torch, calls):
    def ergo_mm(x, w, small_rows, captured, pdl):
        calls.append("ergo_mm")
        return torch.mm(x, w)

    def ergo_relu2(x):
        calls.append("ergo_relu2")
        return x

    def ergo_router_logits(x, weight_rows, dot_rows):
        calls.append("ergo_router_logits")
        return torch.zeros(x.shape[0], weight_rows.shape[0])

    def ergo_router(logits, bias, top_k, scale):
        calls.append("ergo_router")
        ids = torch.zeros(logits.shape[0], top_k, dtype=torch.int32)
        weights = torch.ones(logits.shape[0], top_k)
        return ids, weights

    def ergo_mxfp4_experts(*args, **kwargs):
        calls.append("ergo_mxfp4_experts")
        append = kwargs.get("append")
        rows = args[0].shape[0]
        return torch.zeros(2 * rows if append is not None else rows, 8)

    def ergo_feed_forward_join(routed, shared, shared_norm, h, *args):
        calls.append("ergo_feed_forward_join")
        return h, routed

    return SimpleNamespace(
        ergo_mm=ergo_mm,
        ergo_relu2=ergo_relu2,
        ergo_router_logits=ergo_router_logits,
        ergo_router=ergo_router,
        ergo_mxfp4_experts=ergo_mxfp4_experts,
        ergo_feed_forward_join=ergo_feed_forward_join,
        _SMALL_GEMM_ROWS=16,
        _ROUTER_DOT_ROWS=15,
    )


def _state(torch, calls):
    modeling = _fake_modeling(torch, calls)
    target = SimpleNamespace(
        _scale_ones=torch.ones(4),
        _enable_pdl=False,
        _router_logits=modeling.ergo_router_logits,
        _tp_sum=lambda x: calls.append("tp_sum") or x,
    )
    target._moe_feed_forward = lambda L, x, h, next_norm, num_tokens, dp_sizes, captured: (
        calls.append("target._moe_feed_forward") or (h, x)
    )
    pretrained_config = SimpleNamespace(
        rms_norm_eps=1e-12, moe_routed_scaling_factor=2.8284271247461903
    )
    core = SimpleNamespace(
        checkpoint=pretrained_config,
        model_config=SimpleNamespace(pretrained_config=pretrained_config),
        dims=SimpleNamespace(
            top_k=2,
            num_experts=4,
            inter=4,
            expert_offset=0,
            local_experts=4,
            dtype=torch.float32,
        ),  # fmt: skip
    )
    owner = SimpleNamespace(
        fc1_w=torch.ones(4, 4, 4, dtype=torch.uint8),
        fc1_s=torch.ones(4, 4, 1, dtype=torch.uint8),
        fc2_w=torch.ones(4, 8, 2, dtype=torch.uint8),
        fc2_s=torch.ones(4, 8, 1, dtype=torch.uint8),
        norm=torch.ones(4, 8),
    )
    layer = SimpleNamespace(
        shared_up=torch.ones(8, 4, dtype=torch.bfloat16),
        shared_down=torch.ones(4, 8, dtype=torch.bfloat16),
        router=torch.ones(4, 8),
        router_bias=torch.ones(4),
        owner=owner,
        slots=owner,
        shared_norm=torch.ones(8),
        post_ffn_norm=torch.ones(8),
        ffn_branch=torch.ones(8),
        ffn_residual=torch.ones(8),
    )
    state = {
        "recipe": recipe.RECIPE.name,
        "modeling": modeling,
        "target": target,
        "core": core,
        "layer_weights": layer,
        "next_norm": torch.ones(8),
    }
    x = torch.ones(3, 8, dtype=torch.bfloat16)
    h = torch.ones(3, 8, dtype=torch.float32)
    inputs = InputPack(tensors={"x": x, "h": h}, metadata={}, seed=0)
    return state, inputs


def test_chain_calls_the_production_moe_forward():
    torch = pytest.importorskip("torch")
    calls: list = []
    state, inputs = _state(torch, calls)
    handle = ModuleHandle(module=state["core"], state=state, introspection={})
    call = recipe.chain(handle, inputs)
    assert calls == []
    assert call() is not None
    assert calls == ["target._moe_feed_forward"]


def test_make_inputs_builds_bf16_x_and_fp32_h():
    torch = pytest.importorskip("torch")
    from moduleperf.adapters.base import RunSpec

    case = MoeV2ModuleAdapter().validate_row(_row())
    run = RunSpec(case=case, candidate_id="cid", requested_config={})
    ctx = SimpleNamespace(rank=1, device="cpu", random_seed=7)
    state, _ = _state(torch, [])
    handle = ModuleHandle(module=state["core"], state=state, introspection={})
    inputs = recipe.make_inputs(run, handle, ctx)
    assert inputs.tensors["x"].shape == (64, 8192)
    assert inputs.tensors["x"].dtype == torch.bfloat16
    assert inputs.tensors["h"].shape == (64, 8192)
    assert inputs.tensors["h"].dtype == torch.float32

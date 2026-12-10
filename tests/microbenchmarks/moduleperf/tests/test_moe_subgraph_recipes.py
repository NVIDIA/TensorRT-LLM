# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for the registry-dispatched V2 MoE subgraph recipes."""

from __future__ import annotations

import ast
import csv
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
from moduleperf.adapters.base import InputPack, ModuleHandle
from moduleperf.adapters.moe_subgraph import MoeV2SubgraphAdapter, _impl
from moduleperf.recipes import (
    v2_beam_moe,
    v2_deepseek_v41_moe,
    v2_glm5_next_moe,
    v2_kimi_k31_moe,
    v2_minimax_m3_1_flash_moe,
    v2_mistral_large4_moe,
)
from moduleperf.recipes.subgraph import ChainStage, get_recipe, recipes

torch = pytest.importorskip("torch", reason="moduleperf recipe construction requires CPU torch")

pytestmark = pytest.mark.cpu_only

_REPO = Path(__file__).resolve().parents[4]
_CASES = Path(__file__).resolve().parents[1] / "cases"
_BEAM_TEST = (
    _REPO / "tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/"
    "test_checkpoint_layout_nvfp4.py"
)
_BEAM_LAYOUT = (
    _REPO / "tensorrt_llm/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/layout.py"
)


def _rows(name: str) -> list[dict[str, str]]:
    with (_CASES / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def _row(recipe: str, **overrides: str) -> dict[str, str]:
    row = dict(next(r for r in _rows("smoke_moe_subgraph.csv") if r["recipe"] == recipe))
    row.update(overrides)
    return row


def _source_function(path: Path, name: str, namespace: dict) -> object:
    """Exec one top-level function of ``path`` without importing its module."""
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def _ctx(rank: int = 0, world_size: int = 1, seed: int = 3) -> SimpleNamespace:
    return SimpleNamespace(rank=rank, world_size=world_size, device="cpu", random_seed=seed)


def _expand(row: dict[str, str]):
    adapter = MoeV2SubgraphAdapter()
    case = adapter.validate_row(row)
    return adapter, case, next(iter(adapter.expand(case)))


# --------------------------------------------------------------------------- registry


@pytest.mark.parametrize(
    "name", sorted(n for n, r in recipes("moe").items() if r.impl == "v2_subgraph")
)
def test_every_recipe_is_registered_with_layout_source_and_semantics(name):
    impl = _impl(name)
    recipe = get_recipe("moe", name)
    assert impl.RECIPE is recipe
    assert recipe.stages == ("router", "experts")
    assert recipe.weight_semantics == "synthetic_random"
    assert ".py:" in recipe.weight_layout_source
    for hook in ("specialize", "validate", "build", "make_inputs", "chain", "stages"):
        assert callable(getattr(impl, hook))


def test_unknown_recipe_is_rejected_on_cpu():
    with pytest.raises(ValueError, match="unsupported moe recipe"):
        MoeV2SubgraphAdapter().validate_row({**_row("beam_router_experts_nvfp4"), "recipe": "nope"})


@pytest.mark.parametrize("row", _rows("smoke_moe_subgraph.csv"), ids=lambda r: r["recipe"])
def test_smoke_rows_validate_with_recipe_identity_and_e2e_case(row):
    _, case, run = _expand({**row, "e2e_case_id": "e2e__demo"})
    assert case.impl == "v2_subgraph"
    assert case.provenance["e2e_case_id"] == "e2e__demo"
    assert case.provenance["recipe"]["name"] == row["recipe"]
    assert case.provenance["recipe"]["weight_semantics"] == "synthetic_random"
    assert run.candidate_id.startswith(f"moe__v2_subgraph__{row['recipe']}__ws1__")


def test_inkling2_rejects_moe_tensor_parallelism():
    row = next(r for r in _rows("smoke_moe.csv") if r["recipe"] == "inkling2_router_experts_nvfp4")
    with pytest.raises(ValueError, match="moe_tp_size must be 1"):
        MoeV2SubgraphAdapter().validate_row({**row, "moe_ep_size": "2", "moe_tp_size": "2"})


def test_recipe_quant_mismatch_is_rejected():
    with pytest.raises(ValueError, match="measures quant=FP8_BLOCK_SCALES"):
        MoeV2SubgraphAdapter().validate_row(_row("glm5_next_router_experts_fp8", quant="NVFP4"))


# --------------------------------------------------------------------------- Beam


def test_beam_production_geometry_matches_constants():
    namespace: dict = {}
    tree = ast.parse(
        (_REPO / "tensorrt_llm/_torch/modeling_v2/models/beam/_constants.py").read_text()
    )
    for node in tree.body:
        if isinstance(node, ast.Assign) and node.targets[0].id in {
            "SUPPORTED_CONFIG",
            "ROUTER_EPS",
        }:
            exec(compile(ast.Module(body=[node], type_ignores=[]), "c", "exec"), namespace)
    config = namespace["SUPPORTED_CONFIG"]
    geometry = v2_beam_moe.get_geometry("beam")
    assert geometry.hidden_size == config["hidden_size"] == 5120
    assert geometry.intermediate_size == config["moe_intermediate_size"] == 2560
    assert geometry.num_experts == config["num_experts"] == 256
    assert geometry.top_k == config["num_experts_per_tok"] == 8
    assert (geometry.n_group, geometry.topk_group) == (config["n_group"], config["topk_group"])
    assert geometry.routed_scaling_factor == config["routed_scaling_factor"]
    assert geometry.router_eps == namespace["ROUTER_EPS"]


@pytest.mark.parametrize("rows,cols", [(640, 320), (5120, 40), (130, 6)])
def test_beam_scale_swizzle_matches_unit_test_reference_and_layout(rows, cols):
    reference = _source_function(_BEAM_TEST, "swizzle_offset", {})
    numel = _source_function(
        _BEAM_LAYOUT, "swizzled_numel", {"SWIZZLE_ROWS": 128, "SWIZZLE_COLS": 4}
    )
    assert v2_beam_moe.swizzled_numel(rows, cols) == numel(rows, cols)
    for m in range(rows):
        for k in range(cols):
            assert v2_beam_moe.swizzle_offset(m, k, cols) == reference(m, k, cols)


def _fake_interleave(linear):
    rows, cols = linear.shape
    out = torch.zeros(v2_beam_moe.swizzled_numel(rows, cols), dtype=torch.uint8)
    for m in range(rows):
        for k in range(cols):
            out[v2_beam_moe.swizzle_offset(m, k, cols)] = linear[m, k]
    return out


def _small_beam(monkeypatch):
    geometry = v2_beam_moe.BeamMoeGeometry(
        key="beam_cpu_h128_i64_e8_k2",
        hidden_size=128,
        intermediate_size=64,
        num_experts=8,
        top_k=2,
        n_group=2,
        topk_group=1,
        routed_scaling_factor=2.5,
        router_eps=1e-20,
        geometry_source="CPU regression geometry",
    )
    monkeypatch.setitem(v2_beam_moe.BEAM_MODEL_GEOMETRIES, geometry.key, geometry)
    monkeypatch.setattr(v2_beam_moe, "_interleave", _fake_interleave)
    return geometry


def test_beam_bank_layout_matches_reference_unswizzle(monkeypatch):
    geometry = _small_beam(monkeypatch)
    bank, shared = v2_beam_moe.build_expert_bank(
        geometry=geometry, moe_tp_size=2, num_experts=3, seed=5, device="cpu"
    )
    unswizzle = _source_function(_BEAM_TEST, "unswizzle", {"torch": torch})
    unswizzle.__globals__["swizzle_offset"] = _source_function(_BEAM_TEST, "swizzle_offset", {})
    expected = {"gate": (32, 128), "up": (32, 128), "down": (128, 32)}
    for kind, (rows, cols) in expected.items():
        proj = bank[kind]
        assert proj["weight"].shape == (3, rows, cols // 2) and proj["weight"].dtype == torch.uint8
        assert proj["weight_scale"].shape == (3, v2_beam_moe.swizzled_numel(rows, cols // 16))
        linear = unswizzle(proj["weight_scale"][1], rows, cols // 16)
        assert int(linear.min()) >= 0x28 and int(linear.max()) < 0x48
        assert torch.allclose(proj["g"] * proj["input_scale"], torch.ones(3))
        assert torch.allclose(proj["alpha"], proj["input_scale"] * proj["weight_scale_2"])
    assert shared == [True] * 3


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"moe_ep_size": "4", "moe_tp_size": "1"}, "moe_ep_size must be 1"),
        ({"cuda_graph": "true"}, "cuda_graph=false"),
    ],
)
def test_beam_rejects_unsupported_rows(overrides, match):
    with pytest.raises(ValueError, match=match):
        MoeV2SubgraphAdapter().validate_row(_row("beam_router_experts_nvfp4", **overrides))


def _install(monkeypatch, name: str, **attrs) -> None:
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, module)


def test_beam_chain_and_stages_follow_production_order(monkeypatch):
    geometry = _small_beam(monkeypatch)
    events: list = []
    ids = torch.tensor([[0, 5]] * 4)
    weights = torch.full((4, 2), 0.5)

    def router(x, weight, bias, *, n_group, topk_group, top_k, eps):
        events.append("router")
        assert weight.dtype == torch.float32 and weight.shape == (8, 128)
        assert (n_group, topk_group, top_k, eps) == (2, 1, 2, 1e-20)
        return {"ids": ids, "weights": weights}

    def dispatch(x, expert_ids, mixing, provider):
        events.append("dispatch")
        assert expert_ids is ids and mixing is weights
        return provider(5, x)

    def expert(rows, bank, e, shared):
        events.append(("expert", e, shared))
        assert bank["gate"]["weight"].shape == (8, 32, 64)
        return rows

    pkg = "tensorrt_llm._torch.modeling_v2.models.beam"
    _install(
        monkeypatch, f"{pkg}.ops.moe.beam_grouped_topk_router", beam_grouped_topk_router=router
    )
    _install(monkeypatch, f"{pkg}.dispatch_combine", dispatch_and_combine=dispatch)
    _install(monkeypatch, f"{pkg}.full_model_nvfp4__sm_103__tp4.expert", nvfp4_swiglu_expert=expert)
    row = _row(
        "beam_router_experts_nvfp4",
        model=geometry.key,
        num_tokens="4",
        world_size="2",
        simulated_parallel="false",
        moe_tp_size="2",
    )
    adapter, case, run = _expand(row)
    handles = [adapter.build(run, _ctx(rank, 2)) for rank in range(2)]
    assert [h.introspection["parallel_mapping"]["tp_rank"] for h in handles] == [0, 1]
    assert [h.state["local_expert_offset"] for h in handles] == [0, 0]
    assert handles[0].state["expert_seed"] != handles[1].state["expert_seed"]
    inputs = adapter.make_inputs(run, handles[0], _ctx(0, 2))
    out = adapter.run(handles[0], inputs)()
    assert out is inputs.tensors["x"]
    assert events == ["router", "dispatch", ("expert", 5, True)]
    events.clear()
    stages = adapter.stage_callables(handles[0], inputs)
    assert [s.name for s in stages] == ["router", "experts"]
    assert all(isinstance(s, ChainStage) for s in stages)
    events.clear()
    stages[1].call()
    assert events == ["dispatch", ("expert", 5, True)]


# --------------------------------------------------------------------------- GLM5-Next


def test_glm5_next_paths_follow_row_count_and_kernel_shape():
    _, case, _ = _expand(_row("glm5_next_router_experts_fp8"))
    assert case.config["experts_path"] == "decode_moe"
    assert case.config["local_intermediate_size"] == 512
    assert case.workload["num_experts"] == 288 and case.workload["hidden_size"] == 4096
    _, case, _ = _expand(
        _row(
            "glm5_next_router_experts_fp8",
            num_tokens="64",
            world_size="4",
            simulated_parallel="false",
        )
    )
    assert case.config["experts_path"] == "fp8_block_scale_moe_runner"
    with pytest.raises(ValueError, match="moe_tp_size 4"):
        MoeV2SubgraphAdapter().validate_row(_row("glm5_next_router_experts_fp8", moe_tp_size="2"))
    with pytest.raises(ValueError, match="moe_ep_size must be 1"):
        MoeV2SubgraphAdapter().validate_row(
            _row("glm5_next_router_experts_fp8", moe_ep_size="4", moe_tp_size="1", num_tokens="64")
        )


_GLM_TP2 = {"world_size": "2", "simulated_parallel": "false", "moe_tp_size": "2"}


@pytest.mark.parametrize(
    "num_tokens,per_rank,match",
    [
        # Rank 0 has 2 rows -> decode_moe; rank 1 has 14 -> the fp8 runner.
        ("8", "[2,14]", "different MoeLayer.partial branches"),
        # Both ranks <= 4 rows -> decode_moe at I_local 1024, which the kernel rejects.
        ("3", "[2,4]", "moe_tp_size 4"),
        ("2", "", "moe_tp_size 4"),
    ],
)
def test_glm5_next_path_is_decided_by_every_rank_row_count(num_tokens, per_rank, match):
    row = _row(
        "glm5_next_router_experts_fp8",
        num_tokens=num_tokens,
        per_rank_num_tokens=per_rank,
        **_GLM_TP2,
    )
    with pytest.raises(ValueError, match=match):
        MoeV2SubgraphAdapter().validate_row(row)


def test_glm5_next_uniform_per_rank_counts_pick_one_path():
    _, case, _ = _expand(
        _row(
            "glm5_next_router_experts_fp8",
            num_tokens="8",
            per_rank_num_tokens="[6,10]",
            **_GLM_TP2,
        )
    )
    assert case.config["experts_path"] == "fp8_block_scale_moe_runner"
    assert case.config["local_intermediate_size"] == 1024
    _, case, _ = _expand(
        _row(
            "glm5_next_router_experts_fp8",
            num_tokens="3",
            per_rank_num_tokens="[1,4,3,4]",
            world_size="4",
            simulated_parallel="false",
        )
    )
    assert case.config["experts_path"] == "decode_moe"
    assert case.config["local_intermediate_size"] == 512


def _small_glm(monkeypatch):
    geometry = v2_glm5_next_moe.Glm5NextMoeGeometry(
        key="glm_cpu_h256_i1024_e4_k2",
        hidden_size=256,
        intermediate_size=1024,
        num_experts=4,
        top_k=2,
        routed_scaling_factor=2.5,
        swiglu_limit=10.0,
        max_num_tokens=64,
        geometry_source="CPU regression geometry",
    )
    monkeypatch.setitem(v2_glm5_next_moe.GLM5_NEXT_MODEL_GEOMETRIES, geometry.key, geometry)
    return geometry


def test_glm5_next_weights_match_production_layout(monkeypatch):
    geometry = _small_glm(monkeypatch)
    t = v2_glm5_next_moe.build_moe_weights(
        geometry=geometry, num_experts=4, inter=128, seed=1, device="cpu"
    )
    assert t["router"].shape == (4, 256) and t["router"].dtype == torch.bfloat16
    assert t["bias"].dtype == torch.float32
    assert t["w31"].shape == (4, 256, 256) and t["w31"].dtype == torch.float8_e4m3fn
    assert (
        t["s31"].shape == (4, 2, 2)
        and t["w2"].shape == (4, 256, 128)
        and t["s2"].shape == (4, 2, 1)
    )

    def dequant(w, s):  # decode_moe.py:93-96
        r, c = w.shape
        return (w.float().view(r // 128, 128, c // 128, 128) * s[:, None, :, None]).view(r, c)

    for e in range(4):
        for w, s in ((t["w31"][e], t["s31"][e]), (t["w2"][e], t["s2"][e])):
            expanded = s.repeat_interleave(128, 0).repeat_interleave(128, 1)
            assert expanded.shape == w.shape
            assert torch.equal(dequant(w, s), w.float() * expanded)
    for s in (t["s31"], t["s2"], t["shared_gate_up_scale"], t["shared_down_scale"]):
        assert s.dtype == torch.float32
        exponents = torch.log2(s)
        assert torch.equal(exponents, exponents.round())
        assert float(exponents.min()) >= -9 and float(exponents.max()) <= -6
    sw31, ss31, sw2, ss2 = t["shared_decode"]
    gate, up = t["shared_gate_up"].chunk(2)
    assert torch.equal(sw31.view(torch.uint8), torch.cat([up, gate]).view(torch.uint8))
    assert torch.equal(ss31, torch.cat(t["shared_gate_up_scale"].chunk(2)[::-1]))
    assert sw2 is t["shared_down"] and ss2 is t["shared_down_scale"]


_GLM_PKG = "tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4"
_GLM_FFN = _REPO / "tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4"
_GLM_FFN = _GLM_FFN / "layers/ffn.py"


def _production_partial(namespace: dict) -> object:
    """Exec ``ffn.py``'s own ``MoeLayer.partial`` against ``namespace``'s op stand-ins."""
    tree = ast.parse(_GLM_FFN.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MoeLayer")
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "partial")
    node.returns = None
    node.args.args[1].annotation = None
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(_GLM_FFN), "exec"), namespace)
    return namespace["partial"]


def _install_fake_glm(monkeypatch, calls: list) -> None:
    """Fake ``ffn`` whose ``MoeLayer.partial`` is the production source."""

    @dataclass
    class GatedWeights:
        gate_up: object
        gate_up_scale: object
        down: object
        down_scale: object

    @dataclass
    class MoeWeights:
        router: object
        bias: object
        w31: object
        s31: object
        w2: object
        s2: object
        shared: object
        shared_decode: object

    def decode_moe(*args):
        calls.append(("decode", args))
        return torch.full((args[0].shape[0], args[0].shape[1]), 2.0, dtype=torch.bfloat16)

    def quantize(x):
        calls.append(("quantize", x))
        return x, x

    def gated(shared, x_fp8, x_scale, limit):
        calls.append(("shared", shared, x_fp8, x_scale, limit))
        return torch.ones(x_fp8.shape[0], x_fp8.shape[1])

    class MoeLayer:
        def __init__(self, w, dims, layer_idx):
            self.w, self.hidden = w, dims.hidden
            self.limit, self.scaling = dims.swiglu_limit, dims.routed_scaling
            self.logits = None
            assert dims.moe_intermediate_local == 512 and dims.num_experts == 4

        def router_logits(self, x):
            calls.append(("router", x))
            if self.logits is None or self.logits.shape[0] != x.shape[0]:
                self.logits = torch.zeros(x.shape[0], 4)
            return self.logits

        def _runner(self, logits, x_fp8, x_scale):
            calls.append(("runner", logits, x_fp8, x_scale))
            return torch.zeros(x_fp8.shape[0], x_fp8.shape[1])

    MoeLayer.partial = _production_partial(
        {
            "torch": torch,
            "decode_moe": decode_moe,
            "fp8_quantize_1x128": quantize,
            "_gated_from_fp8": gated,
            "DECODE_MOE_ROWS": v2_glm5_next_moe.DECODE_MOE_ROWS,
        }
    )
    _install(
        monkeypatch,
        f"{_GLM_PKG}.layers.ffn",
        MoeWeights=MoeWeights,
        GatedWeights=GatedWeights,
        MoeLayer=MoeLayer,
        _gated_from_fp8=gated,
    )
    _install(monkeypatch, f"{_GLM_PKG}.ops.moe.decode_moe", decode_moe=decode_moe)
    _install(
        monkeypatch, f"{_GLM_PKG}.ops.quantization.fp8_quantize_1x128", fp8_quantize_1x128=quantize
    )


def _same(a, b) -> bool:
    """Same object, or the same tensor storage, shape and stride (``reshape`` views)."""
    if a is b:
        return True
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return (a.data_ptr(), a.shape, a.stride()) == (b.data_ptr(), b.shape, b.stride())
    return False


def _glm_handle(monkeypatch, num_tokens: str):
    geometry = _small_glm(monkeypatch)
    calls: list = []
    _install_fake_glm(monkeypatch, calls)
    adapter, case, run = _expand(
        _row(
            "glm5_next_router_experts_fp8",
            model=geometry.key,
            num_tokens=num_tokens,
            moe_tp_size="2",
            cuda_graph="false",
        )
    )
    handle = adapter.build(run, _ctx())
    inputs = adapter.make_inputs(run, handle, _ctx())
    return adapter, case, handle, inputs, calls


@pytest.mark.parametrize("num_tokens", ["1", "4"])
def test_glm5_next_decode_stage_passes_production_partial_arguments(monkeypatch, num_tokens):
    adapter, case, handle, inputs, calls = _glm_handle(monkeypatch, num_tokens)
    assert case.config["experts_path"] == "decode_moe"
    assert handle.state["local_expert_offset"] == 0
    layer, x = handle.module["layer"], inputs.tensors["x"]
    w = layer.w

    adapter.run(handle, inputs)()
    assert [c[0] for c in calls] == ["router", "decode"]
    production = calls[1][1]
    calls.clear()

    stages = adapter.stage_callables(handle, inputs)
    assert [s.name for s in stages] == ["router", "experts"]
    assert [c[0] for c in calls] == ["router"]
    assert _same(calls[0][1], x)
    logits = layer.logits
    calls.clear()
    stages[1].call()
    assert [c[0] for c in calls] == ["decode"], "the experts stage must not re-run the router"
    staged = calls[0][1]
    expected = (x, logits, w.bias, layer.scaling, layer.limit, w.w31, w.s31, w.w2, w.s2) + tuple(
        w.shared_decode
    )
    assert len(staged) == len(production) == len(expected) == 13
    for i, (got, prod, want) in enumerate(zip(staged, production, expected)):
        assert _same(got, want), f"decode_moe argument {i}"
        assert _same(got, prod), f"decode_moe argument {i} differs from MoeLayer.partial"
    assert (staged[3], staged[4]) == (2.5, 10.0)


def test_glm5_next_runner_stage_matches_production_partial(monkeypatch):
    adapter, case, handle, inputs, calls = _glm_handle(monkeypatch, "8")
    assert case.config["experts_path"] == "fp8_block_scale_moe_runner"
    layer, x = handle.module["layer"], inputs.tensors["x"]

    chain_out = adapter.run(handle, inputs)()
    assert [c[0] for c in calls] == ["router", "quantize", "runner", "shared"]
    production = calls[1:]
    calls.clear()

    stages = adapter.stage_callables(handle, inputs)
    assert [c[0] for c in calls] == ["router"]
    calls.clear()
    stage_out = stages[1].call()
    assert [c[0] for c in calls] == ["quantize", "runner", "shared"]
    assert _same(calls[0][1], x) and _same(production[0][1], x)
    assert calls[1][1] is production[1][1] is layer.logits
    assert calls[2][1] is layer.w.shared and calls[2][4] == layer.limit == 10.0
    assert torch.equal(stage_out, chain_out)


# --------------------------------------------------------------------------- Kimi K3.1


_KIMI_ROUTING = _REPO / "tensorrt_llm/_torch/modeling_v2/models/kimi_k31/routing.py"
_KIMI_MEMSET = (
    _REPO / "tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/moe/rubin_moe_output_memset.py"
)


def _module_constants(path: Path, names: set[str]) -> dict:
    """Exec the top-level assignments of ``names`` in ``path`` without importing it."""
    namespace: dict = {}
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets: list[str] = []
            for target in node.targets:
                if isinstance(target, ast.Name):
                    targets.append(target.id)
                elif isinstance(target, ast.Tuple):
                    targets.extend(e.id for e in target.elts if isinstance(e, ast.Name))
            if any(name in names for name in targets):
                exec(
                    compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace
                )
    return namespace


def test_kimi_k31_production_geometry_matches_constants():
    routing = _module_constants(_KIMI_ROUTING, {"_SHAPE", "_SHAPE_FIELDS", "_ROUTED_EXPERT_WIDTH"})
    memset = _module_constants(_KIMI_MEMSET, {"_HIDDEN", "_TOP_K"})
    shape = dict(zip(routing["_SHAPE_FIELDS"], routing["_SHAPE"]))
    geometry = v2_kimi_k31_moe.get_geometry("kimi_k3_1_pro")
    assert geometry.hidden_size == shape["hidden_size"] == 7168
    assert geometry.num_experts == shape["num_experts"] == 896
    assert geometry.top_k == shape["num_experts_per_token"] == 16
    assert geometry.routed_hidden_size == memset["_HIDDEN"] == 3584
    assert geometry.intermediate_size == routing["_ROUTED_EXPERT_WIDTH"] == 3072


def test_kimi_k31_weight_shapes_match_production_layout():
    # EP8 rank0 (112 experts), MoE TP 1: inter 3072, latent 3584 (no padding).
    shapes = v2_kimi_k31_moe.expert_weight_shapes(112, 3072, 3584, 1)
    assert shapes["fc1_w"] == (112, 6144, 1792)
    assert shapes["fc1_s"] == (112, 6144, 224)
    assert shapes["fc2_w"] == (112, 3584, 1536)
    assert shapes["fc2_s"] == (112, 3584, 192)
    # MoE TP 4: inter 768.
    shapes = v2_kimi_k31_moe.expert_weight_shapes(112, 3072, 3584, 4)
    assert shapes["fc1_w"] == (112, 1536, 1792)
    assert shapes["fc1_s"] == (112, 1536, 224)
    assert shapes["fc2_w"] == (112, 3584, 384)
    assert shapes["fc2_s"] == (112, 3584, 48)


def _small_kimi(monkeypatch):
    geometry = v2_kimi_k31_moe.KimiK31MoeGeometry(
        key="kimi_cpu_h512_r512_i128_e8_k2",
        hidden_size=512,
        routed_hidden_size=512,
        intermediate_size=128,
        num_experts=8,
        top_k=2,
        num_expert_group=1,
        gate_cap=4.0,
        linear_cap=25.0,
        routed_scaling_factor=1.0,
        geometry_source="CPU regression geometry",
    )
    monkeypatch.setitem(v2_kimi_k31_moe.KIMI_K31_MODEL_GEOMETRIES, geometry.key, geometry)
    return geometry


def test_kimi_k31_chain_and_stages_follow_production_order(monkeypatch):
    geometry = _small_kimi(monkeypatch)
    events: list = []
    logits = torch.zeros(4, geometry.num_experts)
    ids = torch.zeros(4, geometry.top_k, dtype=torch.int32)
    weights = torch.ones(4, geometry.top_k)
    latent_in = torch.zeros(4, geometry.routed_hidden_size)
    x4 = torch.zeros(4, geometry.routed_hidden_size // 2, dtype=torch.uint8)
    sf = torch.zeros(4 * geometry.routed_hidden_size // 16, dtype=torch.uint8)
    t2e = torch.zeros(4, dtype=torch.int32)
    t2l = torch.zeros(4, dtype=torch.int32)
    e2p = torch.zeros(4, geometry.top_k, dtype=torch.int32)
    p2e = torch.zeros(4, dtype=torch.int32)
    n = torch.zeros(1, dtype=torch.int32)
    h = torch.zeros(4, geometry.intermediate_size // 2, dtype=torch.uint8)
    h_sf = torch.zeros(4 * geometry.intermediate_size // 16, dtype=torch.uint8)

    def router(mat_a, mat_b):
        events.append(("router", mat_a, mat_b))
        assert mat_a.shape == (4, geometry.hidden_size)
        assert mat_b.shape == (geometry.hidden_size, geometry.num_experts)
        return logits

    def noaux(router_logits, bias, n_group, topk_group, top_k, scale):
        events.append(("noaux", router_logits, n_group, topk_group, top_k, scale))
        assert router_logits is logits
        assert (n_group, topk_group, top_k, scale) == (1, 1, geometry.top_k, 1.0)
        return weights, ids

    def gemm(mat_a, mat_b):
        events.append(("gemm", mat_a, mat_b))
        assert mat_a.shape == (4, geometry.hidden_size)
        assert mat_b.shape == (geometry.routed_hidden_size, geometry.hidden_size)
        return latent_in

    def quant(input_, global_scale, sf_vec_size, sf_use_ue8m0, is_sf_swizzled_layout):
        events.append(("quant", input_, global_scale, sf_vec_size, is_sf_swizzled_layout))
        assert input_ is latent_in
        assert (sf_vec_size, sf_use_ue8m0, is_sf_swizzled_layout) == (16, False, False)
        return x4, sf

    def sort(token_selected_experts, token_final_scales, num_experts, top_k, offset, local, tile):
        events.append(("sort", token_selected_experts, token_final_scales, offset, local, tile))
        assert token_selected_experts is ids and token_final_scales is weights
        assert (num_experts, top_k, tile) == (geometry.num_experts, geometry.top_k, 128)
        return t2e, t2l, e2p, p2e, torch.zeros(1, dtype=torch.int32), n

    def memset(out, mn_limit, e2p_, p2e_, n_, tile, top_k, ep_size, enable_alltoall):
        events.append(("memset", out, ep_size, enable_alltoall))
        assert out.shape == (4, geometry.routed_hidden_size)
        assert (tile, top_k, enable_alltoall) == (128, geometry.top_k, False)

    def fc1(
        x,
        w,
        x_sf,
        w_sf,
        alpha,
        group,
        mn_limit,
        p2e_,
        n_,
        global_sf,
        num_experts,
        top_k,
        local,
        offset,
        tile,
        activation_type,
        situ_beta,
        situ_linear_beta,
    ):
        events.append(("fc1", x, activation_type, situ_beta, situ_linear_beta, offset, local))
        assert x is x4
        assert x_sf.shape == (4, geometry.routed_hidden_size // 16)
        assert (activation_type, situ_beta, situ_linear_beta) == (
            9,
            geometry.gate_cap,
            geometry.linear_cap,
        )
        return h, h_sf

    def fc2(
        x,
        w,
        x_sf,
        w_sf,
        alpha,
        out,
        group,
        mn_limit,
        p2e_,
        n_,
        token_final_scales,
        num_experts,
        top_k,
        local,
        offset,
        tile,
    ):
        events.append(("fc2", x, token_final_scales, offset, local))
        assert x is h and x_sf is h_sf
        assert token_final_scales is weights

    pkg = "tensorrt_llm._torch.modeling_v2.models.kimi_k31"
    _install(monkeypatch, f"{pkg}.ops.moe.dsv3_router_gemm_op", dsv3_router_gemm_op=router)
    _install(
        monkeypatch, "tensorrt_llm._torch.modeling_v2.catalog.moe.noaux_tc_op", noaux_tc_op=noaux
    )
    _install(monkeypatch, "tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm", cublas_mm=gemm)
    _install(
        monkeypatch,
        "tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize",
        fp4_quantize=quant,
    )
    _install(monkeypatch, f"{pkg}.ops.moe.rubin_moe_sort", rubin_moe_sort=sort)
    _install(monkeypatch, f"{pkg}.ops.moe.rubin_moe_output_memset", rubin_moe_output_memset=memset)
    _install(monkeypatch, f"{pkg}.ops.moe.rubin_cutedsl_fc1", rubin_cutedsl_fc1=fc1)
    _install(
        monkeypatch, f"{pkg}.ops.moe.rubin_cutedsl_fc2_finalize", rubin_cutedsl_fc2_finalize=fc2
    )
    row = _row(
        "kimi_k31_router_experts_nvfp4",
        model=geometry.key,
        num_tokens="4",
        moe_ep_size="1",
        moe_tp_size="1",
    )
    adapter, case, run = _expand(row)
    handle = adapter.build(run, _ctx())
    inputs = adapter.make_inputs(run, handle, _ctx())
    assert handle.state["local_expert_offset"] == 0
    assert handle.state["local_num_experts"] == geometry.num_experts

    adapter.run(handle, inputs)()
    assert [c[0] for c in events] == [
        "router",
        "gemm",
        "noaux",
        "quant",
        "sort",
        "memset",
        "fc1",
        "fc2",
    ]
    events.clear()

    stages = adapter.stage_callables(handle, inputs)
    assert [s.name for s in stages] == ["router", "experts"]
    assert [c[0] for c in events] == ["router"]
    events.clear()
    stages[1].call()
    assert [c[0] for c in events] == ["gemm", "noaux", "quant", "sort", "memset", "fc1", "fc2"], (
        "experts stage must not re-run the router"
    )


@pytest.mark.parametrize("name", sorted(recipes("moe")))
def test_every_recipe_weight_provenance_passes_raw_row_contract(name):
    from moduleperf.runner import report

    provenance = _impl(name).weight_provenance()
    row = {"status": "success", "weight_provenance": provenance}
    errors = report.success_reproducibility_errors(row)
    assert not [e for e in errors if e.startswith("weight_provenance")]
    assert "checkpoint" in provenance


# --------------------------------------------------------------------------- Mistral Large 4

_ML4_ROUTING = _REPO / "tensorrt_llm/_torch/modeling_v2/models/mistral_large4/routing.py"


def _small_mistral_large4(monkeypatch):
    geometry = v2_mistral_large4_moe.MistralLarge4MoeGeometry(
        key="ml4_cpu_h256_i256_e8_k2",
        hidden_size=256,
        intermediate_size=256,
        num_experts=8,
        top_k=2,
        n_shared_experts=1,
        shared_intermediate_size=256,
        dense_intermediate_size=512,
        geometry_source="CPU regression geometry",
    )
    monkeypatch.setitem(
        v2_mistral_large4_moe.MISTRAL_LARGE4_MODEL_GEOMETRIES, geometry.key, geometry
    )
    return geometry


def _install_fake_mistral_large4_ops(monkeypatch, events: list) -> None:
    """Fake the seven production ops the Mistral Large 4 chain composes."""

    def cublas_mm(mat_a, mat_b, bias, out_dtype, *args):
        events.append(("cublas_mm", mat_a, mat_b, out_dtype))
        return torch.zeros(mat_a.shape[0], mat_b.shape[1], dtype=out_dtype)

    def renorm_moe_routing_op(logits, topk, output_dtype):
        events.append(("routing", logits, topk, output_dtype))
        return (
            torch.zeros(logits.shape[0], topk, dtype=torch.int32),
            torch.full((logits.shape[0], topk), 0.5, dtype=output_dtype),
        )

    def fp4_quantize(input, global_scale, sf_vec_size, sf_use_ue8m0, is_sf_swizzled_layout):
        events.append(("fp4_quantize", input, global_scale, sf_vec_size))
        return (
            torch.zeros(input.shape[0], input.shape[1] // 2, dtype=torch.uint8),
            torch.zeros(input.shape[0] * input.shape[1] // 16, dtype=torch.uint8),
        )

    def fp4_block_scale_moe_runner(
        *args, topk_weights=None, topk_ids=None, tune_max_num_tokens=None
    ):
        events.append(("fp4_runner", args, topk_ids, topk_weights, tune_max_num_tokens))
        hidden = args[10].shape[1]  # gemm2_weights is [E, H, I/2]
        return [torch.zeros(args[2].shape[0], hidden, dtype=torch.bfloat16)]

    def flashinfer_silu_and_mul(x):
        events.append(("silu_mul", x))
        return torch.zeros(x.shape[0], x.shape[1] // 2, dtype=torch.bfloat16)

    def fp8_quantize_1x128_packed_ue8m0(x):
        events.append(("fp8_quantize", x))
        words = -(-(x.shape[1] // 128) // 4)
        return (
            torch.zeros(x.shape, dtype=torch.float8_e4m3fn),
            torch.zeros(x.shape[0], words, dtype=torch.int32),
        )

    def fp8_prequantized_swap_ab_gemm(
        activation, activation_scale, weight, weight_scale, output_dtype, disable_ue8m0_cast
    ):
        events.append(("fp8_gemm", activation, weight))
        return torch.zeros(activation.shape[0], weight.shape[0], dtype=output_dtype)

    _install(monkeypatch, v2_mistral_large4_moe._CUBLAS_MODULE, cublas_mm=cublas_mm)
    _install(
        monkeypatch,
        v2_mistral_large4_moe._ROUTING_MODULE,
        renorm_moe_routing_op=renorm_moe_routing_op,
    )
    _install(monkeypatch, v2_mistral_large4_moe._FP4_QUANT_MODULE, fp4_quantize=fp4_quantize)
    _install(
        monkeypatch,
        v2_mistral_large4_moe._FP4_RUNNER_MODULE,
        fp4_block_scale_moe_runner=fp4_block_scale_moe_runner,
    )
    _install(
        monkeypatch,
        v2_mistral_large4_moe._SILU_MODULE,
        flashinfer_silu_and_mul=flashinfer_silu_and_mul,
    )
    _install(
        monkeypatch,
        v2_mistral_large4_moe._FP8_QUANT_MODULE,
        fp8_quantize_1x128_packed_ue8m0=fp8_quantize_1x128_packed_ue8m0,
    )
    _install(
        monkeypatch,
        v2_mistral_large4_moe._FP8_GEMM_MODULE,
        fp8_prequantized_swap_ab_gemm=fp8_prequantized_swap_ab_gemm,
    )


def test_mistral_large4_production_geometry_matches_routing():
    namespace: dict = {}
    tree = ast.parse(_ML4_ROUTING.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "_SHAPE":
            exec(compile(ast.Module(body=[node], type_ignores=[]), "r", "exec"), namespace)
    shape = namespace["_SHAPE"]
    geometry = v2_mistral_large4_moe.get_geometry("mistral_large4")
    assert geometry.hidden_size == shape[1] == 6144
    assert geometry.num_experts == shape[8] == 128
    assert geometry.top_k == shape[9] == 4
    assert geometry.n_shared_experts == shape[10] == 1
    assert geometry.intermediate_size == shape[11] == 6144
    assert geometry.dense_intermediate_size == shape[12] == 24576


def test_mistral_large4_ue8m0_packing_matches_reference():
    # [N/128, K/128] biased exponents for N=256, K=640 (words=ceil(5/4)=2).
    exponents = torch.tensor(
        [[118, 119, 120, 121, 118], [119, 120, 121, 118, 119]], dtype=torch.int32
    )
    packed = v2_mistral_large4_moe._pack_ue8m0(exponents)
    assert packed.shape == (256, 2) and packed.dtype == torch.int32
    # The operand is MN-major: contiguous along N, column stride N (DeepGEMM's
    # `check_sf_layout` asserts `sf.stride(-2) == 1`).
    assert packed.stride() == (1, 256)
    for row in range(256):
        for col in range(2):
            word = int(packed[row, col])
            for byte in range(4):
                block = 4 * col + byte
                if block >= 5:
                    assert ((word >> (8 * byte)) & 0xFF) == 0
                else:
                    assert ((word >> (8 * byte)) & 0xFF) == int(exponents[row // 128, block])


def test_mistral_large4_weight_shapes_and_scalars(monkeypatch):
    geometry = _small_mistral_large4(monkeypatch)
    router = v2_mistral_large4_moe.build_router_weights(geometry=geometry, seed=1, device="cpu")
    assert router.shape == (8, 256) and router.dtype == torch.bfloat16

    routed = v2_mistral_large4_moe.build_routed_experts(
        geometry=geometry,
        local_num_experts=2,
        local_expert_offset=0,
        moe_tp_size=2,
        tp_rank=0,
        seed=2,
        device="cpu",
    )
    assert routed["fc1_w"].shape == (2, 256, 128) and routed["fc1_w"].dtype == torch.uint8
    assert routed["fc1_s"].shape == (2, 256, 16) and routed["fc1_s"].dtype == torch.float8_e4m3fn
    assert routed["fc2_w"].shape == (2, 256, 64) and routed["fc2_w"].dtype == torch.uint8
    assert routed["fc2_s"].shape == (2, 256, 8) and routed["fc2_s"].dtype == torch.float8_e4m3fn
    assert routed["intermediate_size"] == 128

    shared = v2_mistral_large4_moe.build_shared_expert(
        geometry=geometry, shared_intermediate_size=128, tp_rank=0, seed=3, device="cpu"
    )
    assert shared["mlp_gu"].shape == (256, 256) and shared["mlp_gu"].dtype == torch.float8_e4m3fn
    assert shared["mlp_gu_s"].shape == (256, 1) and shared["mlp_gu_s"].dtype == torch.int32
    assert shared["mlp_gu_s"].stride() == (1, 256)  # MN-major packed UE8M0 operand
    assert shared["mlp_dn"].shape == (256, 128) and shared["mlp_dn"].dtype == torch.float8_e4m3fn
    assert shared["mlp_dn_s"].shape == (256, 1) and shared["mlp_dn_s"].dtype == torch.int32
    assert shared["mlp_dn_s"].stride() == (1, 256)  # MN-major packed UE8M0 operand

    scalars = v2_mistral_large4_moe.build_moe_scalars(
        geometry=geometry, local_num_experts=2, seed=4, device="cpu"
    )
    isc1, ws2_13 = v2_mistral_large4_moe.PROJECTION_SCALARS["fc1"]
    isc2, ws2_2 = v2_mistral_large4_moe.PROJECTION_SCALARS["fc2"]
    assert scalars["gscale"].shape == (1,) and scalars["gscale"].dtype == torch.float32
    assert float(scalars["gscale"][0]) == pytest.approx(1.0 / isc1)
    assert scalars["out1"].shape == (2,) and scalars["out1_gate"].shape == (2,)
    assert scalars["out2"].shape == (2,)
    assert float(scalars["out1"][0]) == pytest.approx((isc1 * ws2_13) / isc2)
    assert float(scalars["out1_gate"][0]) == pytest.approx(isc1 * ws2_13)
    assert float(scalars["out2"][0]) == pytest.approx(isc2 * ws2_2)


def test_mistral_large4_chain_and_stages_follow_production_order(monkeypatch):
    geometry = _small_mistral_large4(monkeypatch)
    events: list = []
    _install_fake_mistral_large4_ops(monkeypatch, events)
    row = _row(
        "mistral_large4_router_experts_nvfp4",
        model=geometry.key,
        num_tokens="4",
        world_size="1",
        simulated_parallel="true",
        moe_tp_size="2",
    )
    adapter, case, run = _expand(row)
    assert case.config["local_intermediate_size"] == 128
    assert case.config["shared_intermediate_size"] == 128
    assert case.config["local_num_experts"] == 8
    handle = adapter.build(run, _ctx())
    inputs = adapter.make_inputs(run, handle, _ctx())

    out = adapter.run(handle, inputs)()
    # Production `_mlp` order: shared expert, router, routed experts, combine.
    assert [e[0] for e in events] == [
        "fp8_quantize",
        "fp8_gemm",
        "silu_mul",
        "fp8_quantize",
        "fp8_gemm",
        "cublas_mm",
        "routing",
        "fp4_quantize",
        "fp4_runner",
    ]
    assert out.shape == (4, 256)

    # The router GEMM reads the transposed gate weight [H, E] and emits fp32 logits.
    cublas = events[5]
    assert cublas[1] is inputs.tensors["x"]
    assert cublas[2].shape == (256, 8)
    assert cublas[3] == torch.float32
    routing = events[6]
    assert routing[2] == 2 and routing[3] == torch.bfloat16

    # The runner call mirrors production `_mlp` (modeling.py:835-840).
    runner = events[8]
    args = runner[1]
    assert args[2] is not None  # hidden_states (xq)
    assert args[16] == 8 and args[17] == 2  # num_experts, top_k
    assert args[20] == 128  # intermediate_size (moe_inter)
    assert args[21] == 0 and args[22] == 8  # local_expert_offset, local_num_experts
    assert args[24] == 1 and args[25] is True and args[26] == 0  # routing method, finalize, act
    assert runner[2] is not None and runner[2].dtype == torch.int32  # topk_ids
    assert runner[3] is not None and runner[3].dtype == torch.bfloat16  # topk_weights

    events.clear()
    stages = adapter.stage_callables(handle, inputs)
    assert [s.name for s in stages] == ["router", "experts"]
    # Materializing the stages runs the router once, not the experts.
    assert [e[0] for e in events] == ["cublas_mm", "routing"]
    events.clear()
    stages[0].call()
    assert [e[0] for e in events] == ["cublas_mm", "routing"]
    events.clear()
    stage_out = stages[1].call()
    assert [e[0] for e in events] == [
        "fp8_quantize",
        "fp8_gemm",
        "silu_mul",
        "fp8_quantize",
        "fp8_gemm",
        "fp4_quantize",
        "fp4_runner",
    ]
    assert torch.equal(stage_out, out)


# --------------------------------------------------------------------------- MiniMax M3.1 Flash

_MINIMAX_M31_OP = (
    _REPO / "tensorrt_llm/_torch/modeling_v2/models/minimax_m3/"
    "minimax_m3_1_flash_nvfp4__sm_107__tp4/kernels/m3_moe/op.py"
)
_MINIMAX_M31_ENGINE = (
    _REPO / "tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/moe/m3_moe_engine.py"
)


def test_minimax_m3_1_flash_production_geometry_matches_constants():
    op = _module_constants(_MINIMAX_M31_OP, {"HIDDEN", "INTER", "NUM_EXPERTS", "TOP_K"})
    engine = _module_constants(
        _MINIMAX_M31_ENGINE, {"HIDDEN", "TOP_K", "ROUTED_SCALING", "SHARED_ALPHA", "SHARED_LIMIT"}
    )
    geometry = v2_minimax_m3_1_flash_moe.get_geometry("minimax_m3_1_flash")
    assert geometry.hidden_size == op["HIDDEN"] == engine["HIDDEN"] == 6144
    assert geometry.intermediate_size == op["INTER"] * 4 == 3072
    assert geometry.num_experts == op["NUM_EXPERTS"] == 128
    assert geometry.top_k == op["TOP_K"] == engine["TOP_K"] == 4
    assert geometry.routed_scaling_factor == engine["ROUTED_SCALING"]
    assert geometry.swiglu_alpha == engine["SHARED_ALPHA"]
    assert geometry.swiglu_limit == engine["SHARED_LIMIT"]


def test_minimax_m3_1_flash_weights_match_production_layout():
    geometry = v2_minimax_m3_1_flash_moe.get_geometry("minimax_m3_1_flash")
    t = v2_minimax_m3_1_flash_moe.build_moe_weights(geometry=geometry, seed=1, device="cpu")
    # Routed NVFP4 experts: packed E2M1 bytes + swizzled E4M3 block scales (M3MoeLayer, op.py:909-986).
    assert t["w3_w1_weight"].shape == (128, 1536, 3072) and t["w3_w1_weight"].dtype == torch.uint8
    assert (
        t["w3_w1_weight_scale"].shape == (128, 1536, 384)
        and t["w3_w1_weight_scale"].dtype == torch.float8_e4m3fn
    )
    assert t["w2_weight"].shape == (128, 6144, 384) and t["w2_weight"].dtype == torch.uint8
    assert (
        t["w2_weight_scale"].shape == (128, 6144, 48)
        and t["w2_weight_scale"].dtype == torch.float8_e4m3fn
    )
    # Router and per-expert scalars (fp32).
    assert t["router_weight"].shape == (128, 6144) and t["router_weight"].dtype == torch.float32
    assert t["bias"].shape == (128,) and t["bias"].dtype == torch.float32
    assert t["fc31_input_scale"].shape == (1,) and t["fc31_input_scale"].dtype == torch.float32
    for key in ("fc31_alpha", "fc31_scale_c", "act_alpha", "act_beta", "act_clamp", "fc2_alpha"):
        assert t[key].shape == (128,) and t[key].dtype == torch.float32, key
    # Shared expert: MXFP8 gate_up/down with UE8M0 swizzled scales (_shared_views, op.py).
    assert (
        t["shared_gate_up"].shape == (1536, 6144)
        and t["shared_gate_up"].dtype == torch.float8_e4m3fn
    )
    assert t["shared_gate_up_scale"].shape == (294912,)
    assert t["shared_down"].shape == (6144, 768) and t["shared_down"].dtype == torch.float8_e4m3fn
    assert t["shared_down_scale"].shape == (147456,)


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"moe_tp_size": "2"}, "moe_tp_size must be 4"),
        ({"moe_ep_size": "2", "moe_tp_size": "1"}, "moe_ep_size must be 1"),
    ],
)
def test_minimax_m3_1_flash_rejects_unsupported_rows(overrides, match):
    with pytest.raises(ValueError, match=match):
        MoeV2SubgraphAdapter().validate_row(
            _row("minimax_m3_1_flash_router_experts_nvfp4", **overrides)
        )


def test_minimax_m3_1_flash_accepts_prefill_rows():
    adapter = MoeV2SubgraphAdapter()
    for num_tokens in ("9", "1024", "131072"):
        case = adapter.validate_row(
            _row("minimax_m3_1_flash_router_experts_nvfp4", num_tokens=num_tokens)
        )
        assert case.workload["num_tokens"] == int(num_tokens)


def test_minimax_m3_1_flash_chain_and_stages_follow_production_order():
    events: list = []
    x = torch.zeros(4, 6144, dtype=torch.bfloat16)
    router_weight = torch.zeros(128, 6144)
    bias = torch.zeros(128)

    def moe_route(xx, w, b):
        events.append("router")
        assert xx is x and w is router_weight and b is bias
        return torch.zeros(4, 4, dtype=torch.int64), torch.zeros(4, 4)

    def m3_moe_engine(xx, layer):
        events.append("experts")
        assert xx is x and layer is module.layer
        return torch.zeros(4, 6144, dtype=torch.bfloat16)

    layer = SimpleNamespace(router_weight=router_weight, bias=bias)
    module = SimpleNamespace(
        state=None, layer=layer, path="decode", m3_moe_engine=m3_moe_engine, moe_route=moe_route
    )
    handle = ModuleHandle(
        module=module,
        state={},
        introspection={"op_name": "minimax_m3_1_flash_router_experts_nvfp4"},
    )
    inputs = InputPack(tensors={"x": x}, metadata={}, seed=0)

    out = v2_minimax_m3_1_flash_moe.chain(handle, inputs)()
    assert events == ["experts"], "the chain is the fused kernel (router is inside it)"
    assert torch.equal(out, torch.zeros(4, 6144, dtype=torch.bfloat16))
    events.clear()

    stages = v2_minimax_m3_1_flash_moe.stages(handle, inputs)
    assert [s.name for s in stages] == ["router", "experts"]
    assert all(isinstance(s, ChainStage) for s in stages)
    assert events == [], "stages() must not run the kernel while splitting the chain"
    stages[0].call()
    assert events == ["router"]
    events.clear()
    stages[1].call()
    assert events == ["experts"]


def test_minimax_m3_1_flash_prefill_path_follows_production_order():
    events: list = []
    x = torch.zeros(16, 6144, dtype=torch.bfloat16)
    logits = torch.zeros(16, 128)
    routed = torch.zeros(16, 6144, dtype=torch.bfloat16)
    shared = torch.zeros(16, 6144, dtype=torch.bfloat16)

    def m3_fp32_linear(xx, w):
        events.append("router")
        return logits

    def fp4_quantize(xx, scale, block, a, b):
        events.append("quantize")
        return xx, torch.zeros(16, 6144 // 16)

    def fp4_block_scale_moe_runner(*args, **kwargs):
        events.append("runner")
        return [routed]

    def m3_silu_and_mul(gu, limit, alpha, beta, native_vec):
        events.append("silu")
        return gu

    def m3_mxfp8_linear(xx, w, s, alpha, dtype, *flags):
        events.append("mxfp8")
        return shared

    core = SimpleNamespace(
        router_weight=torch.zeros(128, 6144),
        bias=torch.zeros(128),
        w3_w1_weight=torch.zeros(128, 1536, 3072, dtype=torch.uint8),
        w3_w1_weight_scale=torch.zeros(128, 1536, 384, dtype=torch.float8_e4m3fn),
        w2_weight=torch.zeros(128, 6144, 384, dtype=torch.uint8),
        w2_weight_scale=torch.zeros(128, 6144, 48, dtype=torch.float8_e4m3fn),
        act_alpha=torch.zeros(128),
        act_beta=torch.zeros(128),
        act_clamp=torch.zeros(128),
        fc31_scale_c=torch.zeros(128),
        fc31_alpha=torch.zeros(128),
        fc2_alpha=torch.zeros(128),
        fc31_input_scale=torch.ones(1),
        shared_gate_up=torch.zeros(1536, 6144, dtype=torch.float8_e4m3fn),
        shared_gate_up_scale=torch.zeros(294912, dtype=torch.uint8),
        shared_down=torch.zeros(6144, 768, dtype=torch.float8_e4m3fn),
        shared_down_scale=torch.zeros(147456, dtype=torch.uint8),
        num_experts=128,
        top_k=4,
        moe_inter=768,
        routed_scaling_factor=2.0,
        swiglu_limit=7.0,
        swiglu_alpha=1.702,
        swiglu_beta=1.0,
        mx_alpha=torch.ones(1),
        moe_max_num_tokens=8192,
    )
    module = SimpleNamespace(
        path="prefill",
        core=core,
        m3_fp32_linear=m3_fp32_linear,
        fp4_quantize=fp4_quantize,
        fp4_block_scale_moe_runner=fp4_block_scale_moe_runner,
        m3_silu_and_mul=m3_silu_and_mul,
        m3_mxfp8_linear=m3_mxfp8_linear,
        routing_minimax2=0,
        act_swiglu=0,
    )

    out = v2_minimax_m3_1_flash_moe._prefill_moe(module, x)
    assert events == ["router", "quantize", "runner", "mxfp8", "silu", "mxfp8"], events
    assert out.shape == (16, 6144)


# --------------------------------------------------------------------------- DeepSeek-V4.1-Flash

_DSV41_CONFIG = _REPO / "tensorrt_llm/_torch/configs/deepseek_v41.py"


def _config_init_defaults(path: Path, cls_name: str, names: set[str]) -> dict[str, object]:
    """Extract named keyword defaults of ``cls_name.__init__`` from ``path`` without importing it."""
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    defaults = {}
    for arg, default in zip(init.args.args[-len(init.args.defaults) :], init.args.defaults):
        if arg.arg in names:
            defaults[arg.arg] = ast.literal_eval(default)
    return defaults


def test_deepseek_v41_production_geometry_matches_config():
    cfg = _config_init_defaults(
        _DSV41_CONFIG,
        "DeepseekV41TextConfig",
        {
            "hidden_size",
            "moe_intermediate_size",
            "n_routed_experts",
            "num_experts_per_tok",
            "n_shared_experts",
            "routed_scaling_factor",
            "swiglu_limit",
            "scoring_func",
            "norm_topk_prob",
        },
    )
    geometry = v2_deepseek_v41_moe.get_geometry("deepseek_v4_1_flash")
    assert geometry.hidden_size == cfg["hidden_size"] == 5120
    assert geometry.intermediate_size == cfg["moe_intermediate_size"] == 2304
    assert geometry.num_experts == cfg["n_routed_experts"] == 384
    assert geometry.top_k == cfg["num_experts_per_tok"] == 6
    assert geometry.n_shared_experts == cfg["n_shared_experts"] == 1
    assert geometry.routed_scaling_factor == cfg["routed_scaling_factor"] == 1.5
    assert geometry.swiglu_limit == cfg["swiglu_limit"] == 10.0
    assert geometry.scoring_func == cfg["scoring_func"] == "sqrtsoftplus"
    assert geometry.norm_topk_prob == cfg["norm_topk_prob"] is True


def test_deepseek_v41_fc1_interleave_and_swizzle():
    # I=128 -> [up64, gate64, up64, gate64] in checkpoint [up | gate] concat indices.
    assert v2_deepseek_v41_moe.fc1_up_gate_interleave_indices(128) == (
        list(range(0, 64)) + list(range(128, 192)) + list(range(64, 128)) + list(range(192, 256))
    )
    # The 128x4 swizzle is the same layout the Beam recipe pins against production.
    for rows, cols in ((128, 4), (256, 8), (512, 12)):
        for m in range(rows):
            for k in range(cols):
                assert v2_deepseek_v41_moe.swizzled_scale_flat_index(m, k, rows, cols) == (
                    v2_beam_moe.swizzle_offset(m, k, cols)
                )


def _small_deepseek_v41(monkeypatch):
    geometry = v2_deepseek_v41_moe.DeepseekV41MoeGeometry(
        key="dsv41_cpu_h128_i128_e8_k2",
        hidden_size=128,
        intermediate_size=128,
        num_experts=8,
        top_k=2,
        n_shared_experts=1,
        routed_scaling_factor=1.5,
        swiglu_limit=10.0,
        scoring_func="sqrtsoftplus",
        norm_topk_prob=True,
        geometry_source="CPU regression geometry",
    )
    monkeypatch.setitem(v2_deepseek_v41_moe.DEEPSEEK_V41_MODEL_GEOMETRIES, geometry.key, geometry)
    return geometry


def test_deepseek_v41_weight_shapes_and_scalars(monkeypatch):
    geometry = _small_deepseek_v41(monkeypatch)
    router = v2_deepseek_v41_moe.build_router_weights(geometry=geometry, seed=1, device="cpu")
    assert router["gate_weight"].shape == (8, 128) and router["gate_weight"].dtype == torch.bfloat16
    assert router["gate_bias"].shape == (8,) and router["gate_bias"].dtype == torch.float32

    routed = v2_deepseek_v41_moe.build_routed_experts(
        geometry=geometry, local_num_experts=4, local_expert_offset=0, seed=2, device="cpu"
    )
    assert routed["fc1_w"].shape == (4, 256, 64) and routed["fc1_w"].dtype == torch.uint8
    assert routed["fc1_s"].shape == (4, 256, 8) and routed["fc1_s"].dtype == torch.float8_e4m3fn
    assert routed["fc2_w"].shape == (4, 128, 64) and routed["fc2_w"].dtype == torch.uint8
    assert routed["fc2_s"].shape == (4, 128, 8) and routed["fc2_s"].dtype == torch.float8_e4m3fn

    scalars = v2_deepseek_v41_moe.build_moe_scalars(
        geometry=geometry, local_num_experts=4, seed=3, device="cpu"
    )
    isc1, ws13 = v2_deepseek_v41_moe.PROJECTION_SCALARS["fc1"]
    isc2, ws2 = v2_deepseek_v41_moe.PROJECTION_SCALARS["fc2"]
    assert float(scalars["g1"][0]) == pytest.approx(1.0 / isc1)
    assert float(scalars["o1_gate"][0]) == pytest.approx(isc1 * ws13)
    assert float(scalars["fc2_global"][0]) == pytest.approx(1.0 / isc2)
    assert float(scalars["fc2_alpha"][0]) == pytest.approx(isc2 * ws2)

    shared = v2_deepseek_v41_moe.build_shared_expert_weights(
        geometry=geometry, seed=4, device="cpu"
    )
    assert shared["w13"].shape == (256, 128) and shared["w13"].dtype == torch.float8_e4m3fn
    assert shared["s13"].shape == (2, 1) and shared["s13"].dtype == torch.float32
    assert shared["w2"].shape == (128, 128) and shared["w2"].dtype == torch.float8_e4m3fn
    assert shared["s2"].shape == (1, 1) and shared["s2"].dtype == torch.float32


def test_deepseek_v41_paths_follow_row_count():
    assert v2_deepseek_v41_moe.experts_path(64) == "fallback"
    assert v2_deepseek_v41_moe.experts_path(1024) == "fused"
    _, case, _ = _expand(_row("deepseek_v41_router_experts_nvfp4"))
    assert case.config["experts_path"] == "fallback"
    assert case.config["local_num_experts"] == 192
    assert case.config["local_intermediate_size"] == 2304


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"moe_ep_size": "4", "moe_tp_size": "1"}, "moe_ep_size must be 2"),
        ({"moe_ep_size": "2", "moe_tp_size": "2"}, "moe_tp_size must be 1"),
    ],
)
def test_deepseek_v41_rejects_unsupported_rows(overrides, match):
    with pytest.raises(ValueError, match=match):
        MoeV2SubgraphAdapter().validate_row(_row("deepseek_v41_router_experts_nvfp4", **overrides))


def _install_fake_deepseek_v41_ops(monkeypatch, events: list) -> None:
    def cublas_mm(mat_a, mat_b, bias, out_dtype, *args):
        events.append(("cublas_mm", mat_a, mat_b, out_dtype))
        return torch.zeros(mat_a.shape[0], mat_b.shape[1], dtype=out_dtype)

    def dsv4_route(logits, bias, top_k, routed_scaling_factor, hidden, weights_dtype):
        events.append(("dsv4_route", logits, top_k, routed_scaling_factor, hidden, weights_dtype))
        return (
            torch.zeros(logits.shape[0], top_k, dtype=torch.int32),
            torch.full((logits.shape[0], top_k), 0.5, dtype=weights_dtype),
        )

    def dsv4_route_nvfp4_quant(
        logits, bias, x, global_scale, top_k, routed_scaling_factor, weights_dtype
    ):
        events.append(
            ("dsv4_route_nvfp4_quant", logits, x, top_k, routed_scaling_factor, weights_dtype)
        )
        return (
            torch.zeros(logits.shape[0], top_k, dtype=torch.int32),
            torch.full((logits.shape[0], top_k), 0.5, dtype=weights_dtype),
            torch.zeros(x.shape[0], x.shape[1] // 2, dtype=torch.uint8),
            torch.zeros(x.shape[0], x.shape[1] // 16, dtype=torch.uint8),
        )

    def nvfp4_fp8_quantize(x, global_scale):
        events.append(("nvfp4_fp8_quantize", x, global_scale))
        return (
            torch.zeros(x.shape[0], x.shape[1] // 2, dtype=torch.uint8),
            torch.zeros(x.shape[0], x.shape[1] // 16, dtype=torch.uint8),
            torch.zeros(x.shape, dtype=torch.float8_e4m3fn),
            torch.zeros(x.shape[0], x.shape[1] // 512, dtype=torch.int32),
        )

    def cute_dsl_moe_nvfp4(
        x_fp4,
        x_sf,
        ids,
        weights,
        fc1_w,
        fc1_s,
        fc2_w,
        fc2_s,
        fc1_alpha,
        fc2_alpha,
        fc2_global,
        swiglu_limit,
        num_experts,
        local_offset,
        out=None,
        tile_size=128,
    ):
        events.append(("cute_dsl_moe_nvfp4", num_experts, local_offset, tile_size))
        return torch.zeros(x_fp4.shape[0], fc2_w.shape[1], dtype=torch.bfloat16)

    class FakeSharedExpert:
        def __init__(self, dim, inter, limit):
            self.limit = limit
            f8, f32 = torch.float8_e4m3fn, torch.float32
            self.w13 = SimpleNamespace(data=torch.empty(2 * inter, dim, dtype=f8))
            self.s13 = SimpleNamespace(data=torch.empty(2 * inter // 128, dim // 128, dtype=f32))
            self.w2 = SimpleNamespace(data=torch.empty(dim, inter, dtype=f8))
            self.s2 = SimpleNamespace(data=torch.empty(dim // 128, inter // 128, dtype=f32))

        def to(self, device):
            # Mirror ``nn.Module.to``: the real ``SharedExpertFp8`` declares CPU parameters,
            # so the recipe must move them to the runner device before filling them.
            return self

        def forward(self, x):
            events.append(("shared_forward", x))
            return torch.zeros(x.shape[0], x.shape[1], dtype=torch.bfloat16)

        def forward_fp8(self, a, a_sf):
            events.append(("shared_forward_fp8", a, a_sf))
            return torch.zeros(a.shape[0], a.shape[1], dtype=torch.bfloat16)

    _install(monkeypatch, v2_deepseek_v41_moe._CUBLAS_MODULE, cublas_mm=cublas_mm)
    _install(
        monkeypatch,
        v2_deepseek_v41_moe._ROUTE_MODULE,
        dsv4_route=dsv4_route,
        dsv4_route_nvfp4_quant=dsv4_route_nvfp4_quant,
    )
    _install(monkeypatch, v2_deepseek_v41_moe._QUANT_MODULE, nvfp4_fp8_quantize=nvfp4_fp8_quantize)
    _install(
        monkeypatch, v2_deepseek_v41_moe._EXPERTS_MODULE, cute_dsl_moe_nvfp4=cute_dsl_moe_nvfp4
    )
    _install(monkeypatch, v2_deepseek_v41_moe._SHARED_MODULE, SharedExpertFp8=FakeSharedExpert)


def test_deepseek_v41_fallback_chain_and_stages_follow_production_order(monkeypatch):
    geometry = _small_deepseek_v41(monkeypatch)
    events: list = []
    _install_fake_deepseek_v41_ops(monkeypatch, events)
    row = _row(
        "deepseek_v41_router_experts_nvfp4",
        model=geometry.key,
        num_tokens="8",
        world_size="1",
        simulated_parallel="true",
        moe_ep_size="2",
        moe_tp_size="1",
    )
    adapter, case, run = _expand(row)
    assert case.config["experts_path"] == "fallback"
    handle = adapter.build(run, _ctx())
    inputs = adapter.make_inputs(run, handle, _ctx())

    out = adapter.run(handle, inputs)()
    assert [e[0] for e in events] == [
        "cublas_mm",
        "dsv4_route_nvfp4_quant",
        "cute_dsl_moe_nvfp4",
        "shared_forward",
    ]
    assert out.shape == (8, 128)

    # Router GEMM reads the transposed gate weight [H, E] and emits fp32 logits.
    cublas = events[0]
    assert cublas[1] is inputs.tensors["x"]
    assert cublas[2].shape == (128, 8)
    assert cublas[3] == torch.float32
    route = events[1]
    assert (
        route[2] is inputs.tensors["x"]
        and route[3] == 2
        and route[4] == 1.5
        and route[5] == torch.float32
    )
    experts = events[2]
    assert (
        experts[1] == 8 and experts[2] == 0 and experts[3] == 128
    )  # num_experts, offset, tile_size

    events.clear()
    stages = adapter.stage_callables(handle, inputs)
    assert [s.name for s in stages] == ["router", "experts"]
    assert [e[0] for e in events] == ["cublas_mm", "dsv4_route_nvfp4_quant"]
    events.clear()
    stages[0].call()
    assert [e[0] for e in events] == ["cublas_mm", "dsv4_route_nvfp4_quant"]
    events.clear()
    stage_out = stages[1].call()
    assert [e[0] for e in events] == ["cute_dsl_moe_nvfp4", "shared_forward"]
    assert torch.equal(stage_out, out)


def test_deepseek_v41_fused_chain_and_stages_follow_production_order(monkeypatch):
    geometry = _small_deepseek_v41(monkeypatch)
    events: list = []
    _install_fake_deepseek_v41_ops(monkeypatch, events)
    row = _row(
        "deepseek_v41_router_experts_nvfp4",
        model=geometry.key,
        num_tokens="1024",
        world_size="1",
        simulated_parallel="true",
        moe_ep_size="2",
        moe_tp_size="1",
    )
    adapter, case, run = _expand(row)
    assert case.config["experts_path"] == "fused"
    handle = adapter.build(run, _ctx())
    inputs = adapter.make_inputs(run, handle, _ctx())

    out = adapter.run(handle, inputs)()
    assert [e[0] for e in events] == [
        "nvfp4_fp8_quantize",
        "cublas_mm",
        "dsv4_route",
        "cute_dsl_moe_nvfp4",
        "shared_forward_fp8",
    ]
    assert out.shape == (1024, 128)

    # The fused boundary quantizes once, routes alone, and runs the shared expert from the FP8 rows.
    quant = events[0]
    assert quant[1] is inputs.tensors["x"]
    cublas = events[1]
    assert cublas[2].shape == (128, 8) and cublas[3] == torch.float32
    route = events[2]
    assert route[2] == 2 and route[3] == 1.5 and route[4] == 128 and route[5] == torch.float32
    experts = events[3]
    assert experts[1] == 8 and experts[2] == 0 and experts[3] == 128
    shared = events[4]
    assert shared[1].dtype == torch.float8_e4m3fn

    events.clear()
    stages = adapter.stage_callables(handle, inputs)
    assert [s.name for s in stages] == ["router", "experts"]
    assert [e[0] for e in events] == ["cublas_mm", "dsv4_route"]
    events.clear()
    stage_out = stages[1].call()
    assert [e[0] for e in events] == [
        "nvfp4_fp8_quantize",
        "cute_dsl_moe_nvfp4",
        "shared_forward_fp8",
    ]
    assert torch.equal(stage_out, out)


def test_deepseek_v41_build_moves_shared_expert_to_the_runner_device(monkeypatch):
    """The recipe moves the CPU-declared shared expert to the runner device before filling it.

    Otherwise the DeepGEMM shared-expert GEMMs fail their ``t.is_cuda()`` layout assert on GPU
    (smoke pipeline 88739261).
    """
    geometry = _small_deepseek_v41(monkeypatch)
    events: list = []
    _install_fake_deepseek_v41_ops(monkeypatch, events)

    moved: list = []

    class RecordingSharedExpert:
        def __init__(self, dim, inter, limit):
            self.limit = limit
            f8, f32 = torch.float8_e4m3fn, torch.float32
            self.w13 = SimpleNamespace(data=torch.empty(2 * inter, dim, dtype=f8))
            self.s13 = SimpleNamespace(data=torch.empty(2 * inter // 128, dim // 128, dtype=f32))
            self.w2 = SimpleNamespace(data=torch.empty(dim, inter, dtype=f8))
            self.s2 = SimpleNamespace(data=torch.empty(dim // 128, inter // 128, dtype=f32))

        def to(self, device):
            moved.append(device)
            return self

        def forward(self, x):
            return torch.zeros(x.shape[0], x.shape[1], dtype=torch.bfloat16)

        def forward_fp8(self, a, a_sf):
            return torch.zeros(a.shape[0], a.shape[1], dtype=torch.bfloat16)

    _install(monkeypatch, v2_deepseek_v41_moe._SHARED_MODULE, SharedExpertFp8=RecordingSharedExpert)
    row = _row(
        "deepseek_v41_router_experts_nvfp4",
        model=geometry.key,
        num_tokens="8",
        world_size="1",
        simulated_parallel="true",
        moe_ep_size="2",
        moe_tp_size="1",
    )
    adapter, _, run = _expand(row)
    adapter.build(run, _ctx())
    assert moved == ["cpu"]

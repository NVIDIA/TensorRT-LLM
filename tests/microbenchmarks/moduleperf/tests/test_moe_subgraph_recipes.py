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
from moduleperf.adapters.moe_subgraph import MoeV2SubgraphAdapter, _impl
from moduleperf.recipes import v2_beam_moe, v2_glm5_next_moe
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


@pytest.mark.parametrize("name", sorted(recipes("moe")))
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
    with pytest.raises(ValueError, match="unsupported moe v2_subgraph recipe"):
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


@pytest.mark.parametrize("name", sorted(recipes("moe")))
def test_every_recipe_weight_provenance_passes_raw_row_contract(name):
    from moduleperf.runner import report

    provenance = _impl(name).weight_provenance()
    row = {"status": "success", "weight_provenance": provenance}
    errors = report.success_reproducibility_errors(row)
    assert not [e for e in errors if e.startswith("weight_provenance")]
    assert "checkpoint" in provenance

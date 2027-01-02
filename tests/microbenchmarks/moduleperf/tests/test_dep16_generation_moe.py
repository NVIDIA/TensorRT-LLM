# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the fixed SM107 generation points."""

from __future__ import annotations

import ast
import csv
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import NamedTuple

import pytest
from moduleperf.adapters.base import InputPack, ModuleAdapterSkip, ModuleHandle
from moduleperf.adapters.moe_faked import MoeV2FakedAdapter
from moduleperf.adapters.moe_module import MoeV2ModuleAdapter
from moduleperf.recipes.faked import _paired_moe
from moduleperf.recipes.faked import kimi_k31_dep16_gen_moe as forced_kimi
from moduleperf.recipes.faked import minimax_m3_1_flash_dep16_gen_moe as forced_m31
from moduleperf.recipes.production import kimi_k31_dep16_gen_moe as kimi
from moduleperf.recipes.production import minimax_m3_1_flash_dep16_gen_moe as m31
from moduleperf.recipes.subgraph import CompositionMismatch

pytestmark = pytest.mark.cpu_only
_ROOT = Path(__file__).resolve().parents[1]


def _generation_row(module, model, rows):
    with (_ROOT / "cases/smoke_moe_module.csv").open(newline="") as csv_file:
        anchor = next(
            row for row in csv.DictReader(csv_file) if row["recipe"] == kimi.dep.RECIPE_NAME
        )
    return dict(
        anchor, model=model, recipe=module.RECIPE_NAME, num_tokens=str(rows), cuda_graph="true"
    )


def _forced_row(row, comm, pattern):
    return dict(
        row,
        impl="v2_faked",
        recipe=row["recipe"].removesuffix("module") + "faked",
        routing_mode="forced",
        comm_pattern=comm,
        expert_pattern=pattern,
    )


@pytest.mark.parametrize(
    "module,model,path",
    [(kimi, "kimi_k3_1_pro", kimi._MODELING), (m31, m31.m31.MODEL, f"{m31._PKG}.moe")],
)
def test_faked_generation_skips_only_missing_model(monkeypatch, module, model, path):
    row = _forced_row(_generation_row(module, model, 768), "local_only", "balanced")
    adapter = MoeV2FakedAdapter()
    (run,) = adapter.expand(adapter.validate_row(row))
    ctx = SimpleNamespace(world_size=16)

    def missing_model(*args):
        raise ModuleNotFoundError(name=path)

    monkeypatch.setattr(module, "build", missing_model)
    with pytest.raises(ModuleAdapterSkip, match="version_incompatible:ModuleNotFoundError"):
        adapter.build(run, ctx)

    def incompatible_model(*args):
        raise AttributeError("missing kernel")

    monkeypatch.setattr(module, "build", incompatible_model)
    with pytest.raises(RuntimeError, match="CompositionMismatch.*missing kernel") as error:
        adapter.build(run, ctx)
    assert not isinstance(error.value, ModuleAdapterSkip)


@pytest.mark.parametrize(
    "module,model,rows",
    [(kimi, "kimi_k3_1_pro", 512), (kimi, "kimi_k3_1_pro", 768), (m31, m31.m31.MODEL, 768)],
)
def test_generation_pair_and_layout(module, model, rows):
    row = _generation_row(module, model, rows)
    native, forced = MoeV2ModuleAdapter(), MoeV2FakedAdapter()
    (run,) = native.expand(native.validate_row(row))
    assert run.case.config["server_role"] == "generation"
    for comm, pattern in (
        ("balanced_alltoall", "balanced"),
        ("balanced_alltoall", "hotspot"),
        ("local_only", "balanced"),
    ):
        fake = _forced_row(row, comm, pattern)
        (variant,) = forced.expand(forced.validate_row(fake))
        paired = _paired_moe.production_run(variant, module)
        assert paired.candidate_id == run.candidate_id
        assert paired.requested_config == run.requested_config
        if pattern == "hotspot":
            ids, routes = _paired_moe.physical_routing(variant.case, "test")
            assert len(ids) == 16 and len(ids[0]) == rows
            assert routes["inter_rank_payload_rows"] == 15 * rows
    for adapter, source in ((native, row), (forced, fake)):
        for invalid in (
            {"world_size": "32", "moe_ep_size": "32"},
            {"enable_attention_dp": "false"},
            {"cuda_graph": "false"},
            {"num_tokens": "1024"},
        ):
            with pytest.raises(ValueError):
                adapter.validate_row({**source, **invalid})


def _source_module(path, names):
    path = _ROOT.parents[2] / (path.replace(".", "/") + ".py")
    tree = ast.parse(path.read_text())
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
    ]
    module = ModuleType("target")
    module.__dict__["NamedTuple"] = NamedTuple
    exec(compile(tree, str(path), "exec"), module.__dict__)
    return module


class _Buffer:
    def __init__(self, shape):
        self.shape = shape
        self.value = None

    def __getitem__(self, item):
        return self

    def contiguous(self):
        return self

    def copy_(self, value):
        self.value = value


def _inputs(rows, top_k):
    tensors = {"hidden_states": _Buffer((rows, 6144)), "logits": _Buffer((rows, 128))}
    tensors.update(expert_ids=_Buffer((rows, top_k)), expert_weights=_Buffer((rows, top_k)))
    return InputPack(tensors=tensors, metadata={}, seed=0)


def test_kimi_generation_uses_graph_and_production_bucket(monkeypatch):
    m = _source_module(
        kimi._MODELING,
        {
            "_Step",
            "latent_moe",
            "_moe_bucket_route",
            "_moe_bucket_rows",
            "_moe_bucket_launch",
            "_moe_dep_gen_streams",
            "_build_runtime",
            "_moe_bucket_quantize",
        },
    )
    m.__dict__.update(
        _ATTENTION_DP=True,
        _HELIX_CP=1,
        _MOE_ROUTE_MAX_M=2048,
        _MOE_ROUTE_SKIP_M={32},
        _CONSTANTS={"generation": {"moe_backend": "megamoe_cutedsl"}},
        _MOE_TOP_K=16,
        _MOE_SCALE=1.0,
    )
    monkeypatch.setattr(kimi.dep.kimi, "_check_geometry", lambda *_: {})
    kimi._check_target(m)
    step = kimi.dep.kimi._step(m, 512, generation=True, all_rank_num_tokens=(512,) * 16)
    assert (
        step.cuda_graph
        and step.num_generations == 128
        and step.rows_per_gen == 4
        and step.num_ctx_tokens == 0
    )
    with pytest.raises(CompositionMismatch):
        kimi._workspace(SimpleNamespace(megamoe=None), None, {}, None, 512)
    bucket = SimpleNamespace(topk_idx=_Buffer((512, 16)), topk_weights=_Buffer((512, 16)))

    event = SimpleNamespace(wait=lambda: None, record=lambda: None)
    comm = SimpleNamespace(
        latent_stream=None,
        latent_fork=event,
        latent_ready=event,
        shared_fork=event,
        shared_join=event,
    )
    rt = SimpleNamespace(
        megamoe=SimpleNamespace(ep_rank=0, chunk_tokens=512),
        moe_comm=comm,
        aux_stream=None,
        shared_gate_up_reserve=0,
    )
    m.__dict__.update(
        megamoe_bucket=lambda *_: bucket,
        _moe_router_input=lambda x: x,
        _moe_latent_gemm=lambda x, _: x,
        _moe_bucket_quantize=lambda *_: None,
        torch=SimpleNamespace(cuda=SimpleNamespace(stream=nullcontext)),
        rubin_linear=lambda x, *_: x,
        route_slot_map=lambda *args, **kw: None,
        router_kwargs=lambda *args, **kw: None,
        rubin_megamoe_in_bucket=lambda b, *_: b,
        logger=SimpleNamespace(info_once=lambda *args, **kw: None),
        _MOE_LATENT_BESIDE_LINE="",
        flashinfer_rmsnorm=lambda x, *_: x,
        _MOE_EPS=1e-6,
        _moe_shared=lambda *_: None,
        _MoeOut=lambda up, _: up,
    )
    layer = SimpleNamespace(
        **dict.fromkeys(
            (
                "router_bias",
                "router",
                "latent_down",
                "latent_up",
                "latent_norm",
                "layer_lb",
                "fc1_w",
                "fc1_s",
                "fc2_w",
                "fc2_s",
                "fc31_alpha",
                "fc2_alpha",
                "fc1_norm_const",
            )
        )
    )
    state = {"layer": layer, "step": step, "rt": rt}
    handle = ModuleHandle(module=m, state=state, introspection={})
    inputs = _inputs(512, 16)
    assert forced_kimi.chain(handle, inputs)() is bucket
    assert bucket.topk_idx.value is inputs.tensors["expert_ids"]
    assert bucket.topk_weights.value is inputs.tensors["expert_weights"]


@pytest.mark.parametrize("fused", [True, False])
def test_minimax_production_launch_consumes_forced_ids(fused):
    path = f"{m31._PKG}.moe"
    source = _ROOT.parents[2] / (path.replace(".", "/") + ".py")
    cls = next(
        n
        for n in ast.parse(source.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "DepMoE"
    )
    tree = ast.Module(body=[n for n in cls.body if isinstance(n, ast.FunctionDef)], type_ignores=[])
    moe = ModuleType("moe")
    exec(compile(tree, str(source), "exec"), moe.__dict__)
    moe.DepMoE = moe
    inputs = _inputs(768, 4)
    bufs = SimpleNamespace(topk_idx_local=_Buffer((768, 4)), topk_weights=_Buffer((768, 4)))
    bucket = SimpleNamespace(
        bufs=bufs, kernel=SimpleNamespace(properties=SimpleNamespace(masks_invalid_routes=False))
    )
    layer = SimpleNamespace(
        _can_fuse=lambda *_: fused,
        _fence=lambda *_: None,
        _input_scale=None,
        gate=SimpleNamespace(e_score_correction_bias=None),
        problem=SimpleNamespace(top_k=4, local_experts=8),
        _weights=None,
        _pre_scale=None,
        ep_size=16,
        factor=2.0,
        layer_idx=3,
        _split_tail=False,
        _quantizer=None,
        _tail_args=(),
        _enable_pdl=False,
    )

    def kernel(**kwargs):
        assert kwargs["bucket"] is bucket
        if fused:
            kwargs["fused_stage"](kwargs["x"], None, bufs)
            return bufs.topk_idx_local.value, bufs.topk_weights.value
        return kwargs["topk_idx"], kwargs["topk_weights"]

    moe.megamoe_cutedsl_nvfp4 = kernel
    moe.route_quant = lambda *_: None
    moe.ExpertStatistic = SimpleNamespace(set_layer=lambda *_: None, maybe_add_info=lambda *_: None)
    moe.get_calibrator = lambda: SimpleNamespace(maybe_collect_or_replay_slots=lambda _, ids: ids)
    handle = ModuleHandle(module=moe, state={"layer": layer, "bucket": bucket}, introspection={})
    assert forced_m31.chain(handle, inputs)() == (
        inputs.tensors["expert_ids"],
        inputs.tensors["expert_weights"],
    )


def test_generation_stage_probes_match_recipe_stages(production_source):
    for mod in (kimi, forced_kimi, m31, forced_m31):
        assert not hasattr(mod, "stages")
    assert kimi.STAGE_PROBES == forced_kimi.STAGE_PROBES
    assert (
        tuple(dict.fromkeys(p.stage for p in kimi.STAGE_PROBES))
        == kimi.RECIPE.stages
        == forced_kimi.RECIPE.stages
        == ("router", "route", "experts", "shared", "latent")
    )
    assert "other" not in kimi.RECIPE.stages
    dep16_path = kimi._MODELING.replace(".", "/") + ".py"
    gen_source = production_source(dep16_path, "_moe_dep_gen_streams")
    for probe in kimi.STAGE_PROBES:
        root, sep, attr = probe.target.partition(":")
        assert sep == ":" and root and attr
        assert attr in gen_source
    assert m31.STAGE_PROBES == forced_m31.STAGE_PROBES == ()
    assert m31.RECIPE.stages == forced_m31.RECIPE.stages == ()

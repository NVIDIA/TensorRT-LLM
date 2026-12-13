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
"""CPU tests of the Kimi K3.1 helix8 production attention recipe (``impl=v2_module``)."""

from __future__ import annotations

import csv
import inspect
import sys
import types
from pathlib import Path
from unittest.mock import Mock, call

import pytest
from moduleperf.adapters.attention_module import AttentionModuleAdapter
from moduleperf.adapters.base import InputPack, ModuleHandle
from moduleperf.recipes import subgraph
from moduleperf.recipes.production import kimi_k31_helix8_attention as prod
from moduleperf.runner.report import registered_stages

pytestmark = pytest.mark.cpu_only

CASES = Path(__file__).resolve().parents[1] / "cases"
CSV_PATH = CASES / "production" / "kimi_k31_helix8_attention.csv"
CASE_ID = "attention__v2_module__kimi_k31_helix8_sparse_decode_b8_kv8k__generation__time"
SINGLE_GPU_ID = "attention__v2_module__kimi_k31_sparse_decode_b8_kv8k__generation__time"


def _row(**overrides: str) -> dict[str, str]:
    with CSV_PATH.open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["recipe"] == prod.RECIPE.name]
    assert len(rows) == 1
    row = dict(rows[0])
    row.update(overrides)
    return row


def test_recipe_is_registered_as_production_module():
    recipe = subgraph.get_recipe("attention", "kimi_k31_helix8_attention_module")
    assert recipe is prod.RECIPE
    assert subgraph.load_impl("attention", recipe.name) is prod
    assert recipe.impl == "v2_module"
    assert recipe.weight_semantics == "production_loader_synthetic"
    assert recipe.stages == ("projection", "attention", "output")
    assert recipe.import_path == prod.__name__
    for fn in ("validate", "build", "make_inputs", "chain", "stages"):
        assert callable(getattr(prod, fn))


def test_case_row_matches_schema_and_existing_recipe_shapes():
    from moduleperf.specs import ATTENTION_CSV_COLUMNS

    with CSV_PATH.open(newline="") as handle:
        assert tuple(next(csv.reader(handle))) == tuple(ATTENTION_CSV_COLUMNS)
    row = _row()
    existing_csv = CASES / "smoke_attention_module.csv"
    with existing_csv.open(newline="") as handle:
        existing = next(r for r in csv.DictReader(handle) if r["case_id"] == SINGLE_GPU_ID)
    assert (
        row["case_id"]
        == CASE_ID
        == existing["case_id"].replace("v2_module__kimi_k31_", "v2_module__kimi_k31_helix8_")
    )
    assert (row["impl"], row["recipe"], row["world_size"]) == ("v2_module", prod.RECIPE.name, "8")
    assert (row["model"], row["e2e_case_id"]) == (prod.MODEL, prod.MODEL)
    # Multi-node rows run in process: the per-candidate relauncher is single-node.
    assert row["isolation"] == "inproc"
    ignored = {"case_id", "impl", "model", "recipe", "world_size", "isolation", "e2e_case_id"}
    ignored.add("notes")
    assert {k: v for k, v in row.items() if k not in ignored} == {
        k: v for k, v in existing.items() if k not in ignored
    }


def test_row_validates_through_module_adapter():
    case = AttentionModuleAdapter().validate_row(_row())
    assert case.impl == "v2_module"
    assert case.provenance["weight_semantics"] == "production_loader_synthetic"
    assert registered_stages(case) == ["projection", "attention", "output"]


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"num_heads": "96"}, "num_heads=128"),
        ({"world_size": "1"}, "world_size=8"),
        ({"phase": "context"}, "generation"),
        ({"num_contexts": "1"}, "generation-only"),
        ({"num_cached_tokens": "1000"}, "2048"),
        ({"predicted_tokens_per_seq": "2"}, "one token"),
        ({"model": "kimi_k31_pro_mxfp4__sm_10x__default"}, "model="),
        ({"dtype": "float16"}, "bfloat16"),
    ],
)
def test_non_production_geometry_is_rejected(overrides, match):
    with pytest.raises(ValueError, match=match):
        AttentionModuleAdapter().validate_row(_row(**overrides))


def _reference_local_len(global_len, tpb, cp, rank):
    """Count the tokens of each page owned by ``rank`` (page g on rank g % cp)."""
    return sum(
        min(tpb, global_len - page * tpb)
        for page in range(-(-global_len // tpb))
        if page % cp == rank
    )


@pytest.mark.parametrize("global_len", [0, 1, 63, 64, 511, 512, 513, 8191, 8192, 10000])
def test_helix_local_len_is_round_robin_pages(global_len):
    for rank in range(prod.HELIX_CP):
        assert prod.helix_local_len(global_len, 64, prod.HELIX_CP, rank) == _reference_local_len(
            global_len, 64, prod.HELIX_CP, rank
        )


def test_step_plan_states_each_ranks_helix_share():
    case = AttentionModuleAdapter().validate_row(_row())
    plans = [prod.step_plan(case, rank) for rank in range(prod.WORLD_SIZE)]
    # The new token (position 8191) is on page 127, owned by CP rank 127 % 8 = 7.
    assert {p["active_rank"] for p in plans} == {7}
    assert [p["inactive"] for p in plans] == [True] * 7 + [False]
    assert [p["local_cached_tokens"] for p in plans] == [1024] * 7 + [1023]
    plan = plans[0]
    assert (plan["batch"], plan["kv_len"], plan["cached_tokens"], plan["position"]) == (
        8,
        8192,
        8191,
        8191,
    )
    assert (plan["pages_per_request"], plan["local_pages_per_request"]) == (128, 16)
    assert plan["max_seq_len"] == 8192
    assert sum(p["local_cached_tokens"] for p in plans) == plan["cached_tokens"]


@pytest.mark.parametrize("rank", [0, 7])
def test_prepare_decode_metadata_refreshes_key_sharding_after_prepare(rank):
    case = AttentionModuleAdapter().validate_row(_row())
    plan = prod.step_plan(case, rank)
    metadata = Mock(spec=["update_helix_param", "prepare", "on_update_kv_lens"])

    prod._prepare_decode_metadata(metadata, plan)

    assert metadata.mock_calls == [
        call.update_helix_param(
            helix_position_offsets=[8191] * 8,
            helix_is_inactive_rank=[rank != 7] * 8,
        ),
        call.prepare(),
        call.on_update_kv_lens(),
    ]


def test_text_config_is_one_mla_layer_of_the_target_constants():
    modeling = types.SimpleNamespace(
        _K31={"hidden_size": 7168, "num_attention_heads": 96, "num_hidden_layers": 93},
        _K31_KDA={"num_heads": 96, "head_dim": 128, "short_conv_kernel_size": 4},
        _K31_DSA={
            "index_num_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
            "index_rope_dim": 0,
        },
    )
    cfg = prod.text_config(modeling, 8192)
    assert cfg["num_hidden_layers"] == 1 and cfg["max_position_embeddings"] == 8192
    assert cfg["linear_attn_config"]["full_attn_layers"] == [prod.LAYER_IDX + 1]
    assert cfg["linear_attn_config"]["kda_layers"] == []
    assert cfg["dsa_config"]["dsa_layers"] == [prod.LAYER_IDX + 1]
    assert cfg["dsa_config"]["index_topk"] == prod.GEOMETRY["index_topk"]
    assert cfg["dsa_config"]["index_num_heads"] == prod.GEOMETRY["index_n_heads"]


_DIMS = types.SimpleNamespace(
    hidden=16, q_lora=6, kv_lora=8, rope=2, nope=3, v_dim=4, index_heads=2, index_dim=5
)


def test_checkpoint_shapes_are_unsharded_export_shapes():
    prefix = "language_model.model.layers.0."
    shape = prod.checkpoint_shape
    assert shape(prefix + "self_attn.kv_a_proj_with_mqa.weight", _DIMS) == (10, 16)
    assert shape(prefix + "self_attn.q_b_proj.weight", _DIMS) == (96 * 5, 6)
    assert shape(prefix + "self_attn.kv_b_proj.weight", _DIMS) == (96 * 7, 8)
    # g / o hold all 96 heads; fill_table cuts this rank's 12.
    assert shape(prefix + "self_attn.g_proj.weight", _DIMS) == (96 * 4, 16)
    assert shape(prefix + "self_attn.o_proj.weight", _DIMS) == (16, 96 * 4)
    assert shape(prefix + "self_attn.indexer.weights_proj.weight", _DIMS) == (2, 16)
    assert shape(prefix + "self_attention_res_proj.weight", _DIMS) == (1, 16)
    with pytest.raises(KeyError, match="no synthetic shape"):
        shape(prefix + "block_sparse_moe.gate.weight", _DIMS)


def test_synthetic_checkpoint_is_bf16_in_checkpoint_shapes():
    torch = pytest.importorskip("torch")
    prefix = "language_model.model.layers.0."
    keys = {prefix + "self_attn.q_a_layernorm.weight", prefix + "self_attn.indexer.k_norm.bias"}
    keys.add(prefix + "self_attn.indexer.wk.weight")
    weights = prod.synthetic_checkpoint(torch, keys, _DIMS, torch.Generator().manual_seed(0))
    assert set(weights) == keys
    assert all(t.dtype == torch.bfloat16 for t in weights.values())
    assert weights[prefix + "self_attn.indexer.wk.weight"].shape == (5, 16)
    norm = weights[prefix + "self_attn.q_a_layernorm.weight"].float()
    assert abs(float(norm.mean()) - 1.0) < 0.2


_PRODUCTION_SOURCE = """
class DecodeTarget:
    def forward(self, attn_metadata):
        rt.dsa_pools.bind(attn_metadata.kv_cache_manager)
        ks_ws=_key_shard_ws(self.core.tp_mapping, attn_metadata)
        st = _build_step_args(attn_metadata, spec_metadata, rt.dsa_pools, decode=True)
        o = mla_generate(L.mla, i, x, st, rt)

def mla_generate(L, i, x, st, rt):
    qr, latent = _mla_project(L, x, st, rt)
    q = rubin_linear(qr, L.q_b, False)
    k8, ks, w = _idx_keys(L, x)
    q8, qs = _idx_queries(L, qr)
    _idx_insert(i, k8[:n], ks[:n], n, st, rt)
    w = rubin_idx_weights(w, qs, _IDX_WEIGHT_SCALE)
    out, gate = _mla_generation(L, i, x, q[:n], latent[:n], q8, w, bufs, st, rt)
    return _mla_output(L, x, out, n, gate)

def _mla_generation(L, i, x, q, latent, q8, w, bufs, st, rt):
    mask = _mla_helix_mask(rows, st)
    out = rubin_dflash2_helix_combine(partial_v, stats, rt.cp_mapping, 96, 128, mask)

class KimiK31ProNvfp4Sm107Helix8Core:
    def __init__(self, model_config):
        self.cp_mapping = model_config.mapping
        self.tp_mapping = _helix_tp_mapping(self.cp_mapping)
        self.dims = _weights.dims(self)
        self.rope_positions = model_config.max_seq_len + _ROPE_HEADROOM

    def post_load_weights(self):
        self._layers = _layer_views(self)
        self._rt = _build_runtime(self)

def _build_runtime(core):
    latent_ws = rubin_latent_ar_workspace(core.tp_mapping, 8, d.latent, 128, 6291456)
"""


def _fake_modeling(source: str):
    namespace: dict = {}
    exec(compile(source, "<fake_helix8>", "exec"), namespace)  # noqa: S102
    return types.SimpleNamespace(**namespace)


def _patch_getsource(monkeypatch, modeling, source):
    core, runtime = source.split("class KimiK31ProNvfp4Sm107Helix8Core")[1].split(
        "def _build_runtime"
    )
    parts = {
        modeling.DecodeTarget.forward: source.split("def mla_generate")[0],
        modeling.mla_generate: "def mla_generate"
        + source.split("def mla_generate")[1].split("def _mla_generation")[0],
        modeling._mla_generation: "def _mla_generation"
        + source.split("def _mla_generation")[1].split("class ")[0],
        modeling.KimiK31ProNvfp4Sm107Helix8Core.__init__: core.split("def post_load_weights")[0],
        modeling.KimiK31ProNvfp4Sm107Helix8Core.post_load_weights: core.split(
            "def post_load_weights"
        )[1],
        modeling._build_runtime: "def _build_runtime" + runtime,
    }
    monkeypatch.setattr(inspect, "getsource", lambda fn: parts[fn])


def test_check_composition_accepts_production_shape(monkeypatch):
    modeling = _fake_modeling(_PRODUCTION_SOURCE)
    _patch_getsource(monkeypatch, modeling, _PRODUCTION_SOURCE)
    prod.check_composition(modeling)


@pytest.mark.parametrize(
    ("old", "new", "match"),
    [
        (
            "o = mla_generate(L.mla, i, x, st, rt)",
            "o = mla_decode(L.mla, i, x, st, rt)",
            "mla_generate",
        ),
        ("_build_step_args(", "_step_args(", "_build_step_args"),
        ("= _mla_generation(L, i, x,", "= _mla_sparse(L, i, x,", "_mla_generation"),
        ("_idx_insert(i,", "_idx_write(i,", "_idx_insert"),
        ("rubin_dflash2_helix_combine(", "helix_combine(", "rubin_dflash2_helix_combine"),
        ("_mla_helix_mask(", "_mask(", "_mla_helix_mask"),
        ("_helix_tp_mapping(self.cp_mapping)", "self.cp_mapping", "_helix_tp_mapping"),
        ("_weights.dims(self)", "_weights.sizes(self)", "dims"),
        ("+ _ROPE_HEADROOM", "+ 0", "_ROPE_HEADROOM"),
        ("_layer_views(self)", "_views(self)", "_layer_views"),
        ("_build_runtime(self)", "_runtime(self)", "_build_runtime"),
        ("rubin_latent_ar_workspace(", "rubin_latent_ws(", "rubin_latent_ar_workspace"),
    ],
)
def test_check_composition_fails_on_renamed_production_call(monkeypatch, old, new, match):
    source = _PRODUCTION_SOURCE.replace(old, new)
    modeling = _fake_modeling(source)
    _patch_getsource(monkeypatch, modeling, source)
    with pytest.raises(RuntimeError, match=match):
        prod.check_composition(modeling)


def _handle(modeling, st, layer="L"):
    state = {
        "recipe": prod.RECIPE.name,
        "layer": layer,
        "rt": "rt",
        "st": st,
        "device": "cpu",
    }
    return ModuleHandle(module=modeling, state=state, introspection={})


def test_chain_calls_production_mla_generate():
    calls = []

    def mla_generate(L, i, x, st, rt):
        calls.append((L, i, x, st, rt))
        return "y"

    modeling = types.SimpleNamespace(mla_generate=mla_generate)
    inputs = InputPack(tensors={"hidden_states": "x"}, metadata={}, seed=0)
    call = prod.chain(_handle(modeling, "st"), inputs)
    assert calls == []
    assert call() == "y"
    assert calls == [("L", prod.LAYER_IDX, "x", "st", "rt")]


class _Rows(list):
    def __getitem__(self, item):
        if isinstance(item, slice):
            return f"{list.__getitem__(self, 0)}[:{item.stop}]"
        return list.__getitem__(self, item)


def _fake_stage_modeling(log):
    def mla_project(L, x, st, rt):
        log.append(("project", L, x))
        return "qr", _Rows(["latent"])

    def rubin_linear(a, w, bias):
        log.append(("linear", a, w))
        return _Rows(["q"])

    def idx_keys(L, x):
        log.append(("idx_keys", x))
        return _Rows(["k8"]), _Rows(["ks"]), "w0"

    def idx_queries(L, qr):
        log.append(("idx_queries", qr))
        return "q8", "qs"

    def idx_insert(i, k8, ks, n, st, rt):
        log.append(("idx_insert", i, k8, ks, n))

    def idx_weights(w, qs, scale):
        log.append(("idx_weights", w, qs, scale))
        return "w"

    def mla_generation(L, i, x, q, latent, q8, w, bufs, st, rt):
        log.append(("generation", i, q, latent, q8, w, len(bufs)))
        return "out", None

    def mla_output(L, x, out, n, gate):
        log.append(("output", out, n, gate))
        return "y"

    return types.SimpleNamespace(
        _mla_project=mla_project,
        rubin_linear=rubin_linear,
        _idx_keys=idx_keys,
        _idx_queries=idx_queries,
        _idx_insert=idx_insert,
        rubin_idx_weights=idx_weights,
        _IDX_WEIGHT_SCALE=0.5,
        _mla_generation=mla_generation,
        _mla_output=mla_output,
        _MLA_PAD_HEADS=4,
        _MLA_LATENT=3,
    )


def test_stages_call_production_sub_functions_on_staged_intermediates(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    log = []
    modeling = _fake_stage_modeling(log)
    st = types.SimpleNamespace(num_tokens=8, num_contexts=0, num_generations=8, cuda_graph=False)
    x = torch.zeros(8, 2)
    inputs = InputPack(tensors={"hidden_states": x}, metadata={}, seed=0)
    layer = types.SimpleNamespace(q_b="L.q_b")
    staged = prod.stages(_handle(modeling, st, layer), inputs)
    assert tuple(stage.name for stage in staged) == prod.RECIPE.stages
    projection_calls = [
        ("project", layer, x),
        ("linear", "qr", "L.q_b"),
        ("idx_keys", x),
        ("idx_queries", "qr"),
        ("idx_insert", prod.LAYER_IDX, "k8[:8]", "ks[:8]", 8),
        ("idx_weights", "w0", "qs", 0.5),
    ]
    generation = ("generation", prod.LAYER_IDX, "q[:8]", "latent[:8]", "q8", "w", 6)
    # Staging ran the projection and the attention once.
    assert [entry[0] for entry in log] == [c[0] for c in projection_calls] + ["generation"]
    log.clear()
    projection, attention, output = (stage.call for stage in staged)
    projection()
    attention()
    assert output() == "y"
    assert log[: len(projection_calls)] == projection_calls
    assert log[-2] == generation
    assert log[-1] == ("output", "out", 8, None)


def test_graph_step_stages_join_the_fork_stream_inside_each_stage(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    events = []

    class _Event:
        def __init__(self, name="stage"):
            self.name = name

        def record(self):
            events.append(("record", self.name))

        def wait(self):
            events.append(("wait", self.name))

    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: "main")
    log = []
    modeling = _fake_stage_modeling(log)
    staged_gate = ("g", _Event("staging"))
    modeling._mla_generation = lambda *a: (log.append("generation"), ("out", staged_gate))[1]
    fork = types.SimpleNamespace(wait_stream=lambda s: events.append(("fork_waits", s)))
    st = types.SimpleNamespace(num_tokens=8, num_contexts=0, num_generations=8, cuda_graph=True)
    inputs = InputPack(tensors={"hidden_states": torch.zeros(8, 2)}, metadata={}, seed=0)
    handle = _handle(modeling, st, types.SimpleNamespace(q_b="L.q_b"))
    handle.state["rt"] = types.SimpleNamespace(fork_stream=fork)
    _, attention, output = (stage.call for stage in prod.stages(handle, inputs))
    events.clear()
    attention()
    # The fork stream joins the stage's stream before, and g's event joins it after.
    assert events == [("fork_waits", "main"), ("wait", "staging")]
    events.clear()
    assert output() == "y"
    # The output stage waits on an event recorded in its own launch, not the staging step's.
    gate = log[-1][3]
    assert events == [("record", "stage")]
    assert gate[0] == "g" and gate[1].name == "stage"


class _FakeMeshTopology:
    _MESH_DIM_CACHE_PREFIX = "_memo_"

    def __init__(self, rank):
        self.rank = rank

    @property
    def cp_group_name(self):
        return self._memo_cp[3]


def _fake_device_mesh(monkeypatch):
    mesh = types.ModuleType("tensorrt_llm._torch.device_mesh")
    mesh.DeviceMeshTopologyImpl = _FakeMeshTopology
    mesh.SingleProcessGroup = type("SingleProcessGroup", (), {})
    for name in ("tensorrt_llm", "tensorrt_llm._torch"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, mesh.__name__, mesh)
    return mesh


def _tp8(built, ranks=range(8), rank=3):
    return types.SimpleNamespace(
        build_mesh=lambda: built.append(True),
        tp_group_pg="tp8_pg",
        tp_rank=rank,
        tp_group=list(ranks),
        tp_group_name="tp8",
    )


def test_torchrun_pins_the_cp_mapping_to_the_tp8_mesh_group(monkeypatch):
    torch = pytest.importorskip("torch")
    mesh = _fake_device_mesh(monkeypatch)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 8)
    registered = []
    monkeypatch.setattr(prod, "_register_host_pg", lambda *a: registered.append(a))
    built = []
    cp = _FakeMeshTopology(rank=3)
    launch = prod._bind_torch_groups(torch, cp, _tp8(built))
    assert built == [True] and len(registered) == 1
    assert registered[0][0] is torch and registered[0][2] is cp
    assert cp._memo_cp == ("tp8_pg", 3, list(range(8)), "tp8")
    assert isinstance(cp._memo_tp[0], mesh.SingleProcessGroup)
    assert cp._memo_tp[1:] == (0, [3], "")
    assert launch["launcher"].startswith("torchrun") and launch["cp_group_name"] == "tp8"


@pytest.mark.parametrize(("ranks", "rank"), [(range(4), 3), (range(8), 2)])
def test_torchrun_rejects_a_mesh_without_the_helix8_group(monkeypatch, ranks, rank):
    torch = pytest.importorskip("torch")
    _fake_device_mesh(monkeypatch)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 8)
    monkeypatch.setattr(prod, "_register_host_pg", lambda *a: None)
    with pytest.raises(RuntimeError, match="TP8 mesh group"):
        prod._bind_torch_groups(torch, _FakeMeshTopology(rank=3), _tp8([], ranks, rank))


def _mapping(cp_group, cp_rank, tp_group, tp_size, tp_rank=0):
    return types.SimpleNamespace(
        rank=3,
        cp_group=cp_group,
        cp_rank=cp_rank,
        tp_group=tp_group,
        tp_size=tp_size,
        tp_rank=tp_rank,
    )


def test_check_groups_accepts_the_helix8_groups_and_rejects_a_lost_pin():
    cp = _mapping(list(range(8)), 3, [3], 1)
    tp = _mapping([], 0, list(range(8)), 8, tp_rank=3)
    prod._check_groups(cp, tp, cp)
    with pytest.raises(RuntimeError, match="CP mapping groups"):
        prod._check_groups(cp, tp, _mapping([3], 0, [3], 1))
    with pytest.raises(RuntimeError, match="repurposed TP group"):
        prod._check_groups(cp, _mapping([], 0, [3], 1, tp_rank=3))


def _latent_ws_modeling(monkeypatch, mla_source="return out"):
    modeling = types.SimpleNamespace(rubin_latent_ar_workspace=lambda mapping: "ws")
    for name in prod._MLA_FUNCTIONS:
        setattr(modeling, name, (lambda: None).__get__(name))
    modeling._build_runtime = lambda core: types.SimpleNamespace(
        moe_comm=types.SimpleNamespace(latent_ws=modeling.rubin_latent_ar_workspace(core))
    )
    sources = {getattr(modeling, n): f"def {n}():\n    {mla_source}" for n in prod._MLA_FUNCTIONS}
    monkeypatch.setattr(inspect, "getsource", lambda fn: sources[fn])
    return modeling


def test_torchrun_runtime_leaves_out_only_the_moe_latent_workspace(monkeypatch):
    modeling = _latent_ws_modeling(monkeypatch)
    build_ws = modeling.rubin_latent_ar_workspace
    rt = prod._runtime_without_latent_ws(modeling, "core")
    assert rt.moe_comm.latent_ws is None
    assert modeling.rubin_latent_ar_workspace is build_ws
    assert modeling._build_runtime("core").moe_comm.latent_ws == "ws"


def test_torchrun_runtime_fails_when_attention_reads_the_latent_workspace(monkeypatch):
    modeling = _latent_ws_modeling(monkeypatch, "return rt.moe_comm.latent_ws")
    with pytest.raises(RuntimeError, match="latent workspace"):
        prod._runtime_without_latent_ws(modeling, "core")


def _fake_modules(monkeypatch, **modules):
    for name in ("tensorrt_llm", "tensorrt_llm._torch"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    for name, attrs in modules.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)


def test_helix_mapping_carries_the_deployed_fifo_cp_config(monkeypatch):
    torch = pytest.importorskip("torch")
    cp_type = types.SimpleNamespace(HELIX="HELIX")
    _fake_modules(
        monkeypatch,
        **{"tensorrt_llm.mapping": {"CpType": cp_type, "Mapping": types.SimpleNamespace}},
    )
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    mapping = prod._helix_mapping(types.SimpleNamespace(rank=5))
    assert mapping.cp_config == {
        "cp_type": "HELIX",
        "fifo_version": 2,
        "tokens_per_block": 128,
        "use_nccl_for_alltoall": False,
    }
    assert (mapping.world_size, mapping.rank, mapping.cp_size, mapping.tp_size) == (8, 5, 8, 1)
    assert (mapping.moe_tp_size, mapping.moe_ep_size, mapping.gpus_per_node) == (2, 4, 4)


def _fake_helix_fifo(monkeypatch, comm_size=8):
    torch = pytest.importorskip("torch")
    calls = []

    class _Native:
        @staticmethod
        def get(mapping):
            calls.append(("get", mapping))
            return types.SimpleNamespace(workspace_tensor=torch.zeros(16, dtype=torch.int64))

    class _Memory:
        @staticmethod
        def get_comm(mapping):
            return types.SimpleNamespace(Get_size=lambda: comm_size)

    _fake_modules(
        monkeypatch,
        **{
            "tensorrt_llm._torch.distributed": {"HelixAllToAllNative": _Native},
            "tensorrt_llm._torch.distributed.mnnvl_memory": {
                "HelixCpMnnvlMemory": _Memory,
                "init_helix_cp_comm": lambda mapping: calls.append(("comm", mapping)),
            },
        },
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    return calls


def test_helix_fifo_builds_the_communicator_then_the_workspace(monkeypatch):
    calls = _fake_helix_fifo(monkeypatch)
    mapping = types.SimpleNamespace(cp_config={"use_nccl_for_alltoall": False, "fifo_version": 2})
    info = prod._helix_fifo(mapping)
    assert calls == [("comm", mapping), ("get", mapping)]
    assert info == {
        "transport": "fifo",
        "fifo_version": 2,
        "communicator": "SimpleNamespace",
        "workspace_bytes": 128,
    }


@pytest.mark.parametrize(
    ("cp_config", "comm_size", "match"),
    [
        ({"cp_type": "HELIX"}, 8, "NCCL all-to-all"),
        ({"use_nccl_for_alltoall": False}, 4, "4 ranks"),
    ],
)
def test_helix_fifo_rejects_nccl_or_a_wrong_group(monkeypatch, cp_config, comm_size, match):
    _fake_helix_fifo(monkeypatch, comm_size)
    with pytest.raises(RuntimeError, match=match):
        prod._helix_fifo(types.SimpleNamespace(cp_config=cp_config))

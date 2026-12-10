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

"""CPU tests of the attention v2_subgraph dispatcher, its recipes and smoke rows."""

from __future__ import annotations

import ast
import csv
import dataclasses
import importlib
import subprocess
import sys
import types
from pathlib import Path

import pytest
from moduleperf.adapters import attention_subgraph as dispatch
from moduleperf.adapters.base import InputPack, ModuleHandle
from moduleperf.adapters.registry import create_adapter_for_impl
from moduleperf.recipes import subgraph
from moduleperf.recipes import v2_beam_attention as beam
from moduleperf.recipes import v2_deepseek_v41_attention as v41
from moduleperf.recipes import v2_glm5_next_attention as glm
from moduleperf.recipes import v2_inkling2_attention as inkling
from moduleperf.recipes import v2_kimi_k31_attention as kimi
from moduleperf.recipes import v2_minimax_m3_attention as minimax
from moduleperf.recipes import v2_mistral_large4_attention as mistral

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "cases" / "smoke_attention_subgraph.csv"


def _rows() -> list[dict[str, str]]:
    with CSV_PATH.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _row(name: str, **overrides: str) -> dict[str, str]:
    row = next(r for r in _rows() if r["recipe"] == name)
    row.update(overrides)
    return row


def test_header_matches_attention_schema():
    from moduleperf.specs import ATTENTION_CSV_COLUMNS

    with CSV_PATH.open(newline="") as handle:
        assert tuple(next(csv.reader(handle))) == tuple(ATTENTION_CSV_COLUMNS)


def _subgraph_recipe_names() -> set[str]:
    return {
        n
        for n in dispatch.recipe_names()
        if subgraph.get_recipe("attention", n).impl == "v2_subgraph"
    }


def test_every_recipe_is_registered_with_layout_and_semantics():
    for name in _subgraph_recipe_names():
        impl = dispatch._impl_for(name)
        recipe = subgraph.get_recipe("attention", name)
        assert impl.RECIPE is recipe
        assert recipe.weight_semantics == "synthetic_random"
        assert ".py:" in recipe.weight_layout_source
        for fn in ("validate", "build", "make_inputs", "chain", "stages"):
            assert callable(getattr(impl, fn))
    assert inkling.RECIPE.stages == ("prologue", "attention")
    assert glm.RECIPE.stages == ("indexer", "attention")
    assert minimax.RECIPE.stages == ("indexer", "attention")
    assert beam.RECIPE.stages == ("prologue", "attention")
    assert mistral.RECIPE.stages == ("indexer", "attention")
    assert kimi.RECIPE.stages == ("indexer", "attention")
    assert v41.RECIPE.stages == ("indexer", "attention")
    assert {r["recipe"] for r in _rows()} == _subgraph_recipe_names()


def test_import_is_cpu_only():
    code = (
        "import sys; import moduleperf.adapters.attention_subgraph as a\n"
        "[a._impl_for(n) for n in a.recipe_names()]\n"
        "assert 'torch' not in sys.modules and 'tensorrt_llm' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], cwd=ROOT.parent, check=True)


def test_rows_route_and_carry_e2e_and_provenance():
    for row in _rows():
        adapter = create_adapter_for_impl("attention", "v2_subgraph")
        assert isinstance(adapter, dispatch.AttentionSubgraphAdapter)
        case = adapter.validate_row(row)
        assert case.impl == "v2_subgraph"
        assert case.provenance["e2e_case_id"] == row["e2e_case_id"] != ""
        stages = subgraph.get_recipe("attention", row["recipe"]).stages
        assert tuple(case.provenance["stages"]) == stages
        assert case.provenance["weight_semantics"] == "synthetic_random"
        assert case.timing["cuda_graph"] is True


@pytest.mark.parametrize(
    "recipe,overrides,match",
    [
        ("inkling2_prologue_paged_attention", {"num_heads": "48"}, "num_heads=12"),
        ("inkling2_prologue_paged_attention", {"num_kv_heads": "8"}, "num_kv_heads=2"),
        ("inkling2_prologue_paged_attention", {"attention_window_size": "512"}, "window"),
        ("inkling2_prologue_paged_attention", {"phase": "context"}, "generation"),
        ("inkling2_prologue_paged_attention", {"kv_cache_dtype": "fp8"}, "BF16"),
        ("glm5_next_sparse_mla_decode", {"num_heads": "64"}, "num_heads=16"),
        ("glm5_next_sparse_mla_decode", {"index_topk": "1024"}, "index_topk=2048"),
        ("glm5_next_sparse_mla_decode", {"model": "custom"}, "model="),
        ("glm5_next_sparse_mla_decode", {"world_size": "4"}, "world_size=1"),
        ("glm5_next_sparse_mla_decode", {"dtype": "float16"}, "bfloat16"),
        ("inkling2_prologue_paged_attention", {"dtype": "float16"}, "bfloat16"),
        ("minimax_m3_sparse_decode", {"num_heads": "64"}, "num_heads=16"),
        ("minimax_m3_sparse_decode", {"index_n_heads": "4"}, "index_n_heads=1"),
        ("minimax_m3_sparse_decode", {"num_cached_tokens": "1000"}, "2048 <"),
        ("minimax_m3_sparse_decode", {"num_cached_tokens": "40000"}, "32768"),
        ("minimax_m3_sparse_decode", {"kv_cache_dtype": "fp8"}, "NVFP4"),
        ("minimax_m3_sparse_decode", {"dtype": "float16"}, "bfloat16"),
        ("beam_thop_attention", {"num_heads": "48"}, "num_heads=12"),
        ("beam_thop_attention", {"num_kv_heads": "8"}, "num_kv_heads=2"),
        ("beam_thop_attention", {"attention_window_size": "1024"}, "window"),
        ("beam_thop_attention", {"phase": "generation"}, "context"),
        ("beam_thop_attention", {"kv_cache_dtype": "fp8"}, "BF16"),
        ("beam_thop_attention", {"num_cached_tokens": "1"}, "num_cached_tokens"),
        ("beam_thop_attention", {"model": "custom"}, "model="),
        ("beam_thop_attention", {"dtype": "float16"}, "bfloat16"),
        ("mistral_large4_sparse_mla_decode", {"num_heads": "16"}, "num_heads=64"),
        ("mistral_large4_sparse_mla_decode", {"index_topk": "1024"}, "index_topk=2048"),
        ("mistral_large4_sparse_mla_decode", {"model": "custom"}, "model="),
        ("mistral_large4_sparse_mla_decode", {"world_size": "4"}, "world_size=1"),
        ("mistral_large4_sparse_mla_decode", {"phase": "context"}, "generation"),
        ("mistral_large4_sparse_mla_decode", {"num_cached_tokens": "1000"}, "2048 <"),
        ("mistral_large4_sparse_mla_decode", {"num_cached_tokens": "40000"}, "32768"),
        ("mistral_large4_sparse_mla_decode", {"kv_cache_dtype": "bf16"}, "fp8_ds_mla"),
        ("mistral_large4_sparse_mla_decode", {"dtype": "float16"}, "bfloat16"),
        ("kimi_k31_sparse_decode", {"num_heads": "96"}, "num_heads=128"),
        ("kimi_k31_sparse_decode", {"index_topk": "1024"}, "index_topk=2048"),
        ("kimi_k31_sparse_decode", {"model": "custom"}, "model="),
        ("kimi_k31_sparse_decode", {"world_size": "4"}, "world_size=1"),
        ("kimi_k31_sparse_decode", {"num_cached_tokens": "1000"}, "2048"),
        ("kimi_k31_sparse_decode", {"kv_cache_dtype": "bf16", "quant_mode": "0"}, "FP8"),
        ("kimi_k31_sparse_decode", {"dtype": "float16"}, "bfloat16"),
        ("deepseek_v41_sparse_decode", {"num_heads": "16"}, "num_heads=64"),
        ("deepseek_v41_sparse_decode", {"index_topk": "1024"}, "index_topk=512"),
        ("deepseek_v41_sparse_decode", {"model": "custom"}, "model="),
        ("deepseek_v41_sparse_decode", {"world_size": "4"}, "world_size=1"),
        ("deepseek_v41_sparse_decode", {"phase": "context"}, "generation"),
        ("deepseek_v41_sparse_decode", {"num_cached_tokens": "1000"}, "1024"),
        ("deepseek_v41_sparse_decode", {"kv_cache_dtype": "bf16", "quant_mode": "0"}, "FP8"),
        ("deepseek_v41_sparse_decode", {"dtype": "float16"}, "bfloat16"),
    ],
)
def test_non_production_geometry_is_rejected(recipe, overrides, match):
    adapter = dispatch.AttentionSubgraphAdapter()
    with pytest.raises(ValueError, match=match):
        adapter.validate_row(_row(recipe, **overrides))


def test_unknown_recipe_is_rejected():
    adapter = dispatch.AttentionSubgraphAdapter()
    with pytest.raises(ValueError, match="unsupported attention recipe"):
        adapter.validate_row(_row("glm5_next_sparse_mla_decode", recipe="minimax_m3_unknown"))


def test_inkling2_step_plan_global_and_sliding():
    adapter = dispatch.AttentionSubgraphAdapter()
    global_case, sliding_case = (
        adapter.validate_row(r) for r in _rows() if r["recipe"] == inkling.RECIPE.name
    )
    plan = inkling.step_plan(global_case)
    assert plan["kv_len"] == 8192 and plan["pages_per_request"] == 256
    assert plan["num_pages"] == 8 * 256 + 3
    assert plan["global_layer"] and plan["window"] == 0 and plan["rel_extent"] == 1024
    plan = inkling.step_plan(sliding_case)
    assert not plan["global_layer"] and plan["window"] == 1024 and plan["rel_extent"] == 1024


def test_glm5_next_step_plan_matches_op_tests():
    case = dispatch.AttentionSubgraphAdapter().validate_row(_row(glm.RECIPE.name))
    plan = glm.step_plan(case)
    # Constants of test_modeling_v2_sparse_mla_decode.py (SELECT_K, WIDTH, BASE_ROW, SUBPAGES).
    assert plan["select_k"] == 512 and plan["out_width"] == 2112
    assert plan["base_row"] == 32 and plan["rows_per_slot"] == 96
    assert plan["kv_lens"] == [8192 - b % 4 for b in range(8)]
    assert plan["num_pools_max"] == plan["pages"] * 32 // 4
    assert plan["bmm1_scale"] == pytest.approx(0.75 * 256**-0.5)


def test_beam_geometry_matches_constants():
    namespace: dict = {}
    tree = ast.parse(
        (ROOT.parents[2] / "tensorrt_llm/_torch/modeling_v2/models/beam/_constants.py").read_text()
    )
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in {
            "SUPPORTED_CONFIG",
            "SLIDING_ROPE_THETA",
            "WORLD_SIZE",
        }:
            exec(compile(ast.Module(body=[node], type_ignores=[]), "c", "exec"), namespace)
    config = namespace["SUPPORTED_CONFIG"]
    world = namespace["WORLD_SIZE"]
    geo = beam.GEOMETRY
    assert geo["num_heads"] == config["num_attention_heads"] // world == 12
    assert geo["num_kv_heads"] == config["num_key_value_heads"] // world == 2
    assert geo["head_dim"] == config["head_dim"] == 128
    assert geo["hidden_size"] == config["hidden_size"] == 5120
    assert geo["sliding_window"] == config["sliding_window"] == 512
    assert geo["rope_theta"] == namespace["SLIDING_ROPE_THETA"] == 10000.0
    assert geo["rms_norm_eps"] == config["rms_norm_eps"] == 1e-6


def test_beam_step_plan_matches_production_geometry():
    adapter = dispatch.AttentionSubgraphAdapter()
    case = adapter.validate_row(_row(beam.RECIPE.name))
    plan = beam.step_plan(case)
    # One TP4 rank: 12 q / 2 kv heads of 128; the window (512) sizes the BF16 pool.
    assert plan["batch"] == 1 and plan["seq_len"] == 17 and plan["total_q_rows"] == 17
    assert plan["sliding"] and plan["window"] == 512
    assert plan["max_seq_len"] == 512 and plan["num_blocks"] == 16
    assert plan["qkv_width"] == (12 + 2 * 2) * 128 == 2048
    # A full-attention layer keeps the same retention-sized pool and attends the whole
    # cache (max_seq_len), matching `_attention.attention(..., window=step["max_seq_len"])`.
    full_case = adapter.validate_row(_row(beam.RECIPE.name, attention_window_size=""))
    full_plan = beam.step_plan(full_case)
    assert not full_plan["sliding"] and full_plan["window"] == full_plan["max_seq_len"] == 512


def test_dispatch_delegates_to_recipe(monkeypatch):
    recipe = subgraph.SubgraphRecipe(
        name="fake_attention_chain",
        module="attention",
        model_core="fake",
        import_path="fake_attention_recipe",
        stages=("a", "b"),
        weight_layout_source="fake.py:1",
    )
    monkeypatch.setitem(subgraph._RECIPES, recipe.name, recipe)
    fake = types.ModuleType("fake_attention_recipe")
    fake.RECIPE = recipe
    fake.build = lambda run, ctx: ModuleHandle(None, {"recipe": recipe.name}, {})
    fake.make_inputs = lambda run, handle, ctx: InputPack({}, {}, 0)
    fake.chain = lambda handle, inputs: lambda: "chain"
    fake.stages = lambda handle, inputs: (
        subgraph.ChainStage("a", lambda: 1),
        subgraph.ChainStage("b", lambda: 2),
    )
    monkeypatch.setitem(sys.modules, "fake_attention_recipe", fake)
    adapter = dispatch.AttentionSubgraphAdapter()
    case = adapter.validate_row(_row(glm.RECIPE.name))
    run = next(iter(adapter.expand(dataclasses.replace(case, recipe=recipe.name))))
    handle = adapter.build(run, _ctx())
    assert handle.introspection["weight_provenance"]["recipe"] == recipe.name
    inputs = adapter.make_inputs(run, handle, _ctx())
    assert adapter.run(handle, inputs)() == "chain"
    assert [s.name for s in adapter.stage_callables(handle, inputs)] == ["a", "b"]
    fake.stages = lambda handle, inputs: (subgraph.ChainStage("b", lambda: 2),)
    with pytest.raises(ValueError, match="stages must be"):
        adapter.stage_callables(handle, inputs)


def test_registry_table_maps_each_recipe_to_its_module():
    for name, module in subgraph.RECIPE_MODULES.items():
        path = f"moduleperf.recipes.{module}"
        recipe = importlib.import_module(path).RECIPE
        assert (recipe.name, recipe.import_path) == (name, path)
        assert subgraph.get_recipe(recipe.module, name) is recipe
    subgraph_recipes = {n for n, r in subgraph.recipes().items() if r.impl == "v2_subgraph"}
    assert subgraph_recipes == set(subgraph.RECIPE_MODULES)


class _Any:
    """Stand-in for torch tensors and op results: every use returns another stand-in."""

    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        return _Any()

    def __call__(self, *args, **kwargs):
        return _Any()

    def __getitem__(self, key):
        return _Any()

    def __setitem__(self, key, value):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def item(self):
        return 1.0

    def __bool__(self):
        return True

    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = __call__
    __truediv__ = __rtruediv__ = __neg__ = __matmul__ = __call__

    def __imul__(self, other):
        return self


#: Ops whose result the recipes unpack, and its length.
_TUPLE_RESULTS = {
    "tile_plan": 2,
    "inkling2_attention_prologue": 4,
    "kpool_select": 3,
    "beam_neox_rope": 2,
    "csa2_indexer_topk_decode": 2,
    "csa2_indexer_descriptors": 4,
    "csa2_swa_slots": 3,
}

#: The required (no-default) parameters of catalog ``thop_attention.__call__``. The recipes must
#: pass every one; the fakes accept any kwargs, so this is what catches a dropped argument at
#: test time rather than a ``TypeError`` from the real op on the cluster.
_THOP_REQUIRED = frozenset(
    {
        "q",
        "k",
        "v",
        "output",
        "output_sf",
        "workspace",
        "sequence_length",
        "host_past_key_value_lengths",
        "host_total_kv_lens",
        "context_lengths",
        "host_context_lengths",
        "host_request_types",
        "max_context_q_len_override",
        "kv_cache_block_offsets",
        "host_kv_cache_pool_pointers",
        "host_kv_cache_pool_mapping",
        "cache_indirection",
        "kv_scale_orig_quant",
        "kv_scale_quant_orig",
        "out_scale",
        "rotary_inv_freq",
        "rotary_cos_sin",
        "latent_cache",
        "q_pe",
        "block_ids_per_seq",
        "attention_sinks",
        "is_fused_qkv",
        "update_kv_cache",
        "predicted_tokens_per_seq",
        "local_layer_idx",
        "num_heads",
        "num_kv_heads",
        "head_size",
        "tokens_per_block",
        "max_num_requests",
        "max_context_length",
        "max_seq_len",
        "attention_window_size",
        "beam_width",
        "mask_type",
        "quant_mode",
        "q_scaling",
        "position_embedding_type",
        "rope_dim",
        "rope_base",
        "rope_scale_type",
        "rope_scale",
        "rope_short_m_scale",
        "rope_long_m_scale",
        "rope_max_positions",
        "rope_original_max_positions",
        "use_paged_context_fmha",
        "attention_input_type",
        "is_mla_enable",
        "chunked_prefill_buffer_batch_size",
        "q_lora_rank",
        "kv_lora_rank",
        "qk_nope_head_dim",
        "qk_rope_head_dim",
        "v_head_dim",
        "rope_append",
        "mrope_rotary_cos_sin",
        "mrope_position_deltas",
        "helix_position_offsets",
        "helix_is_inactive_rank",
        "attention_chunk_size",
        "softmax_stats_tensor",
        "is_spec_decoding_enabled",
        "use_spec_decoding",
        "is_spec_dec_tree",
        "spec_decoding_generation_lengths",
        "spec_decoding_position_offsets",
        "spec_decoding_packed_mask",
        "spec_decoding_bl_tree_mask_offset",
        "spec_decoding_bl_tree_mask",
        "spec_bl_tree_first_sparse_mask_offset_kv",
        "sparse_kv_indices",
        "sparse_kv_offsets",
        "sparse_attn_indices",
        "sparse_attn_offsets",
        "sparse_attn_indices_block_size",
    }
)


class _FakeModule(types.ModuleType):
    def __init__(self, name, calls):
        super().__init__(name)
        self._calls = calls

    def __getattr__(self, attr):
        if attr.startswith("__"):
            raise AttributeError(attr)
        arity = _TUPLE_RESULTS.get(attr)

        def op(*args, **kwargs):
            self._calls.append(attr)
            if attr == "thop_attention":
                missing = _THOP_REQUIRED - kwargs.keys()
                assert not missing, (
                    f"thop_attention missing required argument(s): {sorted(missing)}"
                )
            return tuple(_Any() for _ in range(arity)) if arity else _Any()

        return op


_OP_MODULES = {
    inkling.RECIPE.name: (
        "tensorrt_llm._torch.modeling_v2.models.inkling2.ops.attention.inkling2_attention_prologue",
        "tensorrt_llm._torch.modeling_v2.models.inkling2.ops.attention.inkling2_paged_attention",
        "tensorrt_llm._torch.modeling_v2.models.inkling2.kernels.paged_attention",
        "tensorrt_llm._torch.modeling_v2.catalog._op",
    ),
    glm.RECIPE.name: tuple(
        f"{glm._OPS}.{m}" for m in ("kpool_score", "kpool_select", "sparse_mla_decode")
    ),
    minimax.RECIPE.name: (
        f"{minimax._TARGET}.ops.attention.m3_index_score",
        f"{minimax._TARGET}.ops.long_select",
        f"{minimax._TARGET}.ops.attention.m3_sparse_decode",
        minimax._WRITER,
        "tensorrt_llm._torch.flashinfer_utils",
    ),
    beam.RECIPE.name: (
        "tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm",
        f"{beam._OPS}.beam_neox_rope",
        f"{beam._OPS}.beam_nope_query_scale",
        "tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention",
        f"{beam._OPS}.beam_output_gate",
    ),
    mistral.RECIPE.name: (
        f"{mistral._OPS}.cute_dsl_fp8_paged_mqa_logits",
        f"{mistral._OPS}.cute_dsl_radix_topk_decode",
        f"{mistral._OPS}.convert_req_index_to_global",
        f"{mistral._OPS}.flash_mla_sparse_decode",
        "tensorrt_llm.deep_gemm",
        "tensorrt_llm.flash_mla",
    ),
    kimi.RECIPE.name: (
        f"{kimi._OPS}.cute_dsl_fp8_paged_mqa_logits",
        f"{kimi._OPS}.indexer_topk_decode_gvr",
        f"{kimi._OPS}.indexer_topk_decode",
        f"{kimi._OPS}.convert_req_index_to_global",
        f"{kimi._OPS}.get_paged_mqa_logits_metadata",
        f"{kimi._OPS}.dsa_indexer",
        kimi._THOP,
    ),
    v41.RECIPE.name: (
        f"{v41._OPS}.csa2_indexer_decode",
        f"{v41._OPS}.csa2_sparse_decode",
        f"{v41._OPS}.csa2_indexer_descriptors",
        f"{v41._OPS}.csa2_swa_slots",
        f"{v41._OPS}.csa2_pack_rows",
    ),
}

#: Ops each chain launches, in order (stage callables included).
_CHAIN_OPS = {
    inkling.RECIPE.name: ["inkling2_attention_prologue", "inkling2_paged_attention"],
    glm.RECIPE.name: ["kpool_score", "kpool_select", "sparse_mla_decode"],
    minimax.RECIPE.name: ["m3_index_score", "long_select_blocks", "m3_sparse_decode"],
    beam.RECIPE.name: [
        "flashinfer_rmsnorm",
        "flashinfer_rmsnorm",
        "beam_neox_rope",
        "thop_attention",
        "beam_output_gate",
    ],
    mistral.RECIPE.name: [
        "cute_dsl_fp8_paged_mqa_logits",
        "cute_dsl_radix_topk_decode",
        "convert_req_index_to_global",
        "flash_mla_sparse_decode",
    ],
    kimi.RECIPE.name: [
        "cute_dsl_fp8_paged_mqa_logits",
        "indexer_topk_decode_gvr",
        "convert_req_index_to_global",
        "thop_attention",
    ],
    v41.RECIPE.name: [
        "csa2_indexer_topk_decode",
        "csa2_sparse_decode",
    ],
}


def _ctx(random_seed: int = 0):
    from moduleperf.specs import RunContext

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


@pytest.mark.parametrize("row", _rows(), ids=lambda r: r["case_id"])
def test_real_runspec_builds_and_succeeds_with_complete_provenance(row, monkeypatch):
    from moduleperf.runner import report, worker

    calls: list[str] = []
    fake_torch = _Any()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    for name in _OP_MODULES[row["recipe"]]:
        monkeypatch.setitem(sys.modules, name, _FakeModule(name, calls))
    adapter = dispatch.AttentionSubgraphAdapter()
    case = adapter.validate_row(row)
    run = next(iter(adapter.expand(case)))
    ctx = _ctx(random_seed=7)
    handle = adapter.build(run, ctx)
    inputs = adapter.make_inputs(run, handle, ctx)
    assert inputs.seed == dispatch.inputs_seed(run, ctx)
    if "weight_seed" in handle.introspection:
        recipe = subgraph.get_recipe("attention", row["recipe"])
        assert handle.introspection["weight_seed"] == dispatch.weight_seed(run, ctx, recipe)
    calls.clear()
    adapter.run(handle, inputs)()
    assert [c for c in calls if c in _CHAIN_OPS[row["recipe"]]] == _CHAIN_OPS[row["recipe"]]
    assert [s.name for s in adapter.stage_callables(handle, inputs)] == list(
        case.provenance["stages"]
    )

    result = types.SimpleNamespace(
        actual_config={},
        weight_provenance=report.default_weight_provenance(case),
        parallel_mapping=report.default_parallel_mapping(case, ctx.world_size),
        instrumentation={},
    )
    worker._merge_success_metadata(result, handle, inputs.seed)
    success = {
        "status": "success",
        "requested_config": dict(run.requested_config),
        "actual_config": result.actual_config,
        "weight_provenance": result.weight_provenance,
        "parallel_mapping": result.parallel_mapping,
    }
    assert report.success_reproducibility_errors(success) == []
    assert result.weight_provenance["weight_layout"] == case.provenance["weight_layout_source"]
    assert result.actual_config["recipe"] == row["recipe"]


def test_seeds_follow_candidate_and_run_seed():
    adapter = dispatch.AttentionSubgraphAdapter()
    run = next(iter(adapter.expand(adapter.validate_row(_row(inkling.RECIPE.name)))))
    assert dispatch.inputs_seed(run, _ctx(0)) != dispatch.inputs_seed(run, _ctx(1))
    assert dispatch.weight_seed(run, _ctx(0), inkling.RECIPE) == dispatch.weight_seed(
        run, _ctx(0), inkling.RECIPE
    )


def test_minimax_step_plan_and_cache_layout_match_op_tests():
    case = dispatch.AttentionSubgraphAdapter().validate_row(_row(minimax.RECIPE.name))
    plan = minimax.step_plan(case)
    assert plan["kv_len"] == 8192 and plan["pages_per_request"] == 64
    assert plan["k_tiles"] == 257 and not plan["index_score_early"]
    assert plan["select_early_trigger"] and plan["sm_scale"] == pytest.approx(128**-0.5)
    shapes = minimax.cache_shapes(plan)
    # _m3_nvfp4_cache.build_step: data [pages, 2, 1, PAGE, HEAD_DIM // 2], scales [..., HEAD_DIM // 16].
    assert shapes["kv_data"] == (8 * 64, 2, 1, 128, 64)
    assert shapes["kv_block_scale"] == (8 * 64, 2, 1, 128, 8)
    # test_modeling_v2_m3_index_score._inputs / _score: index_k [pages, PAGE, 128], score [HEADS, tiles, T].
    assert shapes["index_k"] == (8 * 64, 128, 128)
    assert shapes["max_score"] == (1, 257, 8)
    assert shapes["block_table"] == (8, 64)


def test_mistral_large4_step_plan_matches_op_tests():
    case = dispatch.AttentionSubgraphAdapter().validate_row(_row(mistral.RECIPE.name))
    plan = mistral.step_plan(case)
    # flash_mla_sparse_decode.py _DEP4_1M: 64 heads, topk 2048, page_size 32, owners 63.
    assert plan["kv_len"] == 8192 and plan["pages_per_request"] == 256
    assert plan["num_blocks"] == 8 * 256 and plan["table_width"] == 256
    assert plan["stride_factor"] == 63 * 32 and plan["layer_id"] == 1
    assert plan["softmax_scale"] == pytest.approx(128**-0.5)


def test_kimi_step_plan_matches_op_tests():
    case = dispatch.AttentionSubgraphAdapter().validate_row(_row(kimi.RECIPE.name))
    plan = kimi.step_plan(case)
    # One decode row per request at kv8k (8191 cached + 1), 64-token pages, 2048-key top-k.
    assert plan["batch"] == 8 and plan["rows"] == 8 and plan["kv_len"] == 8192
    assert plan["pages_per_request"] == 128 and plan["num_pages"] == 1024
    assert plan["max_context_len"] == 8192 and plan["max_seq_len"] == 8192
    assert plan["stride_factor"] == 64 and plan["layer_id"] == 0
    assert plan["bmm1"] == 192


def test_build_import_failure_becomes_version_skip(monkeypatch):
    from moduleperf.adapters.base import ModuleAdapterSkip

    def missing(run, ctx):
        raise ImportError("no module named inkling2_paged_attention")

    monkeypatch.setattr(inkling, "build", missing)
    run = types.SimpleNamespace(case=types.SimpleNamespace(recipe=inkling.RECIPE.name))
    with pytest.raises(ModuleAdapterSkip, match="version_incompatible"):
        dispatch.AttentionSubgraphAdapter().build(run, None)


def test_dry_run_plans_every_row():
    out = subprocess.run(
        [sys.executable, "-m", "moduleperf", "--case_file", str(CSV_PATH), "--dry_run"],
        cwd=ROOT.parent,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    import json

    plan = json.loads(out)
    assert plan["candidate_count"] == len(_rows())
    assert {c["status"] for c in plan["candidates"]} == {"planned"}

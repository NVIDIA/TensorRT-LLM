# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sm_107 targets' weight tables against the ModelOpt NVFP4 export, on the CPU.

Each target's weights.py owns its table (dep16, helix8, tep8). The table (``w1_rows`` and
``w2_rows``) of a generation server on a layout's last rank, against a snapshot of the export's
safetensors index and shard headers, no tensor bytes (the ``snapshot`` fixture): every source key
exists and every key is read or an expected leftover.
"""

from __future__ import annotations

import copy
import importlib
import re
from types import SimpleNamespace

import pytest
import torch

#: K3.1's MLA (DSA) layers, numbered from 0; every other layer is KDA.
MLA_LAYERS = (*range(3, 88, 4), 91, 92)


#: K3.1's text config, as the export's config.json has it (what the weight tables read).
K31_TEXT = dict(
    hidden_size=7168,
    num_hidden_layers=93,
    vocab_size=163840,
    num_attention_heads=96,
    num_key_value_heads=96,
    q_lora_rank=1536,
    kv_lora_rank=512,
    qk_nope_head_dim=128,
    qk_rope_head_dim=64,
    v_head_dim=128,
    intermediate_size=33792,
    moe_intermediate_size=3072,
    num_experts=896,
    num_experts_per_token=16,
    num_shared_experts=2,
    first_k_dense_replace=1,
    moe_layer_freq=1,
    routed_expert_hidden_size=3584,
    attn_res_block_size=12,
    rms_norm_eps=1e-5,
    linear_attn_config={
        "full_attn_layers": [i + 1 for i in MLA_LAYERS],
        "kda_layers": [i + 1 for i in range(93) if i not in MLA_LAYERS],
        "head_dim": 128,
        "num_heads": 96,
        "short_conv_kernel_size": 4,
    },
    dsa_config={
        "dsa_layers": [i + 1 for i in MLA_LAYERS],
        "index_head_dim": 128,
        "index_k_norm_type": "layernorm",
        "index_num_heads": 32,
        "index_rope_dim": 0,
        "index_skip_topk_offset": 1,
        "index_topk": 2048,
        "index_topk_freq": 1,
    },
)


_MAPPING_ARGS = {
    # Attention DP over 16 ranks, the routed experts EP16.
    "dep16": dict(
        world_size=16, tp_size=16, moe_tp_size=1, moe_ep_size=16, enable_attention_dp=True
    ),
    # Helix CP over 8 ranks for MLA, the same ranks as TP8 elsewhere, MoE TP2 x EP4.
    "helix8": dict(
        world_size=8,
        tp_size=1,
        cp_size=8,
        cp_config={"cp_type": "HELIX"},
        moe_tp_size=2,
        moe_ep_size=4,
    ),
    # Attention TP over 8 ranks, the routed experts EP8.
    "tep8": dict(world_size=8, tp_size=8, moe_tp_size=1, moe_ep_size=8),
}


def mapping_args(layout: str) -> dict:
    """``layout``'s ``Mapping`` keyword arguments (the rank aside), a copy of its own: ``Mapping``
    converts the ``cp_type`` name in place."""
    return copy.deepcopy(_MAPPING_ARGS[layout])


def weights_core(dims, layout: str, role: str, rank: int = 0, vision_config=None, **model_config):
    """A core as a weight table's ``dims`` reads it: the server ``role``, the composite's
    ``vision_config`` and a model config of K3.1's text config, ``layout``'s mapping at ``rank``,
    BF16 and the fields ``model_config``; ``core.dims`` is ``dims(core)``."""
    import torch

    from tensorrt_llm._torch.configs import KimiLinearConfig
    from tensorrt_llm.mapping import Mapping

    core = SimpleNamespace(
        role=role,
        vision_config=vision_config,
        model_config=SimpleNamespace(
            pretrained_config=KimiLinearConfig(**copy.deepcopy(K31_TEXT)),
            mapping=Mapping(rank=rank, **mapping_args(layout)),
            torch_dtype=torch.bfloat16,
            **model_config,
        ),
    )
    core.dims = dims(core)
    return core


pytestmark = pytest.mark.cpu_only

_FAMILY = "tensorrt_llm._torch.modeling_v2.models.kimi_k31"

# --- the export, as its index and shard headers state it ---

#: K3.1's layers by kind: layer 0 has the dense MLP, 1-92 the latent MoE; the MLA (DSA) layers,
#: and the KDA layers (every other one).
_LAYERS = {
    "all": tuple(range(93)),
    "dense": (0,),
    "moe": tuple(range(1, 93)),
    "mla": MLA_LAYERS,
    "kda": tuple(i for i in range(93) if i not in MLA_LAYERS),
}
_EXPERTS = 896

# nvidia/kimi_k31_pro_nvfp4 rev 1d82032: its safetensors index and the headers of its 96 shards
# (992,691 tensors). The text model's: (key under "language_model.", dtype, shape, layers), {i}
# the layer and {e} the routed expert.
_L = "model.layers.{i}."
_ATTN = _L + "self_attn."
_MOE = _L + "block_sparse_moe."
_EXP = _MOE + "experts.{e}."
_CKPT = (
    ("lm_head.weight", "BF16", (163840, 7168), None),
    ("model.embed_tokens.weight", "BF16", (163840, 7168), None),
    (_EXP + "w1.input_scale", "F32", (), "moe"),
    (_EXP + "w1.weight", "U8", (3072, 1792), "moe"),
    (_EXP + "w1.weight_scale", "F8_E4M3", (3072, 224), "moe"),
    (_EXP + "w1.weight_scale_2", "F32", (), "moe"),
    (_EXP + "w2.input_scale", "F32", (), "moe"),
    (_EXP + "w2.weight", "U8", (3584, 1536), "moe"),
    (_EXP + "w2.weight_scale", "F8_E4M3", (3584, 192), "moe"),
    (_EXP + "w2.weight_scale_2", "F32", (), "moe"),
    (_EXP + "w3.input_scale", "F32", (), "moe"),
    (_EXP + "w3.weight", "U8", (3072, 1792), "moe"),
    (_EXP + "w3.weight_scale", "F8_E4M3", (3072, 224), "moe"),
    (_EXP + "w3.weight_scale_2", "F32", (), "moe"),
    (_MOE + "gate.e_score_correction_bias", "F32", (896,), "moe"),
    (_MOE + "gate.weight", "BF16", (896, 7168), "moe"),
    (_MOE + "routed_expert_down_proj.weight", "BF16", (3584, 7168), "moe"),
    (_MOE + "routed_expert_norm.weight", "BF16", (3584,), "moe"),
    (_MOE + "routed_expert_up_proj.weight", "BF16", (7168, 3584), "moe"),
    (_MOE + "shared_experts.down_proj.weight", "F8_E4M3", (7168, 6144), "moe"),
    (_MOE + "shared_experts.down_proj.weight_scale", "U8", (7168, 192), "moe"),
    (_MOE + "shared_experts.gate_proj.weight", "F8_E4M3", (6144, 7168), "moe"),
    (_MOE + "shared_experts.gate_proj.weight_scale", "U8", (6144, 224), "moe"),
    (_MOE + "shared_experts.up_proj.weight", "F8_E4M3", (6144, 7168), "moe"),
    (_MOE + "shared_experts.up_proj.weight_scale", "U8", (6144, 224), "moe"),
    (_L + "input_layernorm.weight", "BF16", (7168,), "all"),
    (_L + "mlp.down_proj.weight", "BF16", (7168, 33792), "dense"),
    (_L + "mlp.gate_proj.weight", "BF16", (33792, 7168), "dense"),
    (_L + "mlp.up_proj.weight", "BF16", (33792, 7168), "dense"),
    (_L + "mlp_res_norm.weight", "BF16", (7168,), "all"),
    (_L + "mlp_res_proj.weight", "BF16", (1, 7168), "all"),
    (_L + "post_attention_layernorm.weight", "BF16", (7168,), "all"),
    (_L + "self_attention_res_norm.weight", "BF16", (7168,), "all"),
    (_L + "self_attention_res_proj.weight", "BF16", (1, 7168), "all"),
    (_ATTN + "A_log", "F32", (128,), "kda"),
    (_ATTN + "b_proj.weight", "F8_E4M3", (96, 7168), "kda"),
    (_ATTN + "b_proj.weight_scale", "U8", (96, 224), "kda"),
    (_ATTN + "dt_bias", "F32", (12288,), "kda"),
    (_ATTN + "f_a_proj.weight", "F8_E4M3", (128, 7168), "kda"),
    (_ATTN + "f_a_proj.weight_scale", "U8", (128, 224), "kda"),
    (_ATTN + "f_b_proj.weight", "BF16", (12288, 128), "kda"),
    (_ATTN + "g_proj.weight", "BF16", (12288, 7168), "mla"),
    (_ATTN + "g_proj.weight", "F8_E4M3", (12288, 7168), "kda"),
    (_ATTN + "g_proj.weight_scale", "U8", (12288, 224), "kda"),
    (_ATTN + "indexer.k_norm.bias", "BF16", (128,), "mla"),
    (_ATTN + "indexer.k_norm.weight", "BF16", (128,), "mla"),
    (_ATTN + "indexer.weights_proj.weight", "BF16", (32, 7168), "mla"),
    (_ATTN + "indexer.wk.weight", "BF16", (128, 7168), "mla"),
    (_ATTN + "indexer.wq_b.weight", "BF16", (4096, 1536), "mla"),
    (_ATTN + "k_conv1d.weight", "F32", (12288, 1, 4), "kda"),
    (_ATTN + "k_proj.weight", "F8_E4M3", (12288, 7168), "kda"),
    (_ATTN + "k_proj.weight_scale", "U8", (12288, 224), "kda"),
    (_ATTN + "kv_a_layernorm.weight", "BF16", (512,), "mla"),
    (_ATTN + "kv_a_proj_with_mqa.weight", "BF16", (576, 7168), "mla"),
    (_ATTN + "kv_b_proj.weight", "BF16", (24576, 512), "mla"),
    (_ATTN + "o_norm.weight", "F32", (128,), "kda"),
    (_ATTN + "o_proj.weight", "BF16", (7168, 12288), "mla"),
    (_ATTN + "o_proj.weight", "F8_E4M3", (7168, 12288), "kda"),
    (_ATTN + "o_proj.weight_scale", "U8", (7168, 384), "kda"),
    (_ATTN + "q_a_layernorm.weight", "BF16", (1536,), "mla"),
    (_ATTN + "q_a_proj.weight", "BF16", (1536, 7168), "mla"),
    (_ATTN + "q_b_proj.weight", "BF16", (18432, 1536), "mla"),
    (_ATTN + "q_conv1d.weight", "F32", (12288, 1, 4), "kda"),
    (_ATTN + "q_proj.weight", "F8_E4M3", (12288, 7168), "kda"),
    (_ATTN + "q_proj.weight_scale", "U8", (12288, 224), "kda"),
    (_ATTN + "v_conv1d.weight", "F32", (12288, 1, 4), "kda"),
    (_ATTN + "v_proj.weight", "F8_E4M3", (12288, 7168), "kda"),
    (_ATTN + "v_proj.weight_scale", "U8", (12288, 224), "kda"),
    ("model.norm.weight", "BF16", (7168,), None),
    ("model.output_attn_res_norm.weight", "BF16", (7168,), None),
    ("model.output_attn_res_proj.weight", "BF16", (1, 7168), None),
)
# The vision tower's and projector's tensors: only their number matters here, never their names.
_VISION = {"vision_tower.": 165, "mm_projector.": 3}
_DTYPES = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "U8": torch.uint8,
    "F8_E4M3": torch.float8_e4m3fn,
}


@pytest.fixture(scope="module")
def snapshot() -> dict[str, tuple[torch.dtype, tuple[int, ...]]]:
    """Every checkpoint key -> (dtype, shape)."""
    keys = {}
    for pattern, dtype, shape, layers in _CKPT:
        spec = (_DTYPES[dtype], shape)
        template = "language_model." + pattern
        for i in _LAYERS[layers] if layers else (None,):
            key = template if i is None else template.replace("{i}", str(i))
            if "{e}" in key:
                keys.update({key.replace("{e}", str(e)): spec for e in range(_EXPERTS)})
            else:
                keys[key] = spec
    for prefix, count in _VISION.items():
        keys.update({f"{prefix}{j}": (torch.bfloat16, (1,)) for j in range(count)})
    assert len(keys) == 992_691
    return keys


def _keys(source) -> tuple[str, ...]:
    return source if isinstance(source, tuple) else (source,)


@pytest.mark.parametrize("layout", ["dep16", "helix8", "tep8"])
def test_table_covers_the_checkpoint(snapshot, layout):
    """Every source key exists, and every key is read or one of the leftovers the rank predicts."""
    W = importlib.import_module(f"{_FAMILY}.kimi_k31_pro_nvfp4__sm_107__{layout}.weights")
    core = weights_core(W.dims, layout, "generation", mapping_args(layout)["world_size"] - 1)
    consumed = {W.CKPT_LM_HEAD}
    rows = (*W.w1_rows(core.dims), *W.w2_rows(core.dims))
    for name, sources in W.manifest(core, rows).items():
        for key, _, _, _ in sources:
            missing = [k for k in _keys(key) if k not in snapshot]
            assert not missing, (name, missing)
            consumed.update(_keys(key))
    leftover = set(snapshot) - consumed
    expected = W.expected_unconsumed(core, snapshot)
    assert leftover == expected, (sorted(leftover - expected)[:5], sorted(expected - leftover)[:5])


@pytest.mark.parametrize("role", [None, "generation"], ids=["aggregated", "generation"])
def test_dep16_keeps_target_and_draft_projections_bf16(monkeypatch, role):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_107__dep16 import (
        modeling,
        weights,
    )

    monkeypatch.setattr(modeling, "disagg_role", lambda: role)
    server_role = modeling._server_role()
    core = weights_core(weights.dims, "dep16", server_role)
    core.levers = modeling._levers(server_role)
    with torch.device("meta"):
        params = weights.declare(weights.dims(core))

    for i in MLA_LAYERS:
        for projection in ("mla_g", "mla_o"):
            assert params[f"l{i}_{projection}"].dtype == torch.bfloat16
    for i in range(1, K31_TEXT["num_hidden_layers"]):
        assert params[f"l{i}_moe_latent_down"].dtype == torch.bfloat16
    for i in range(weights.DRAFT_SHAPE["num_hidden_layers"]):
        for projection in ("o", "gate_up", "down"):
            assert params[f"d_l{i}_{projection}"].dtype == torch.bfloat16


def _shifted_placement(layers=_LAYERS["moe"], shift: int = 7, placed=None):
    """A static expert placement of ``layers``: slot ``s`` of a ``placed`` layer ``i`` (all by
    default) holds expert ``(s + shift * i) % 896``, the other layers keep the identity."""
    from tensorrt_llm.llmapi.llm_args import MoeLoadBalancerConfig

    placed = layers if placed is None else placed
    return MoeLoadBalancerConfig(
        num_slots=_EXPERTS,
        initial_global_assignments={
            i: [(s + shift * i * (i in placed)) % _EXPERTS for s in range(_EXPERTS)] for i in layers
        },
    )


def _experts(source) -> list[int]:
    return [int(re.search(r"\.experts\.(\d+)\.", key).group(1)) for key in _keys(source)]


def _sources(W, core, rows) -> dict:
    """Each destination's sources as data: (keys, index, cut)."""
    return {
        name: [(_keys(key), index, cut) for key, index, cut, _ in sources]
        for name, sources in W.manifest(core, rows).items()
    }


@pytest.mark.parametrize("placed", [_LAYERS["moe"], _LAYERS["moe"][::2]], ids=["all", "mixed"])
@pytest.mark.parametrize("role", ["context", "generation"])
@pytest.mark.parametrize("rank", [0, 15])
def test_dep16_expert_placement_fills_each_slot(snapshot, rank, placed, role):
    """Under a static expert placement each slot of the rank's window reads the expert the
    placement names, the per-slot scalars list the window in slot order, the router's and its
    bias's outputs follow the slots, and every checkpoint key is read or a predicted leftover."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_107__dep16 import (
        weights as W,
    )

    placement = _shifted_placement(placed=placed)
    core = weights_core(W.dims, "dep16", role, rank, moe_load_balancer=placement)
    d = core.dims
    assert set(d.expert_placement) == set(placed)
    manifest = W.manifest(core, (*W.w1_rows(d), *W.w2_rows(d)))
    by_expert = {row.name: row for row in W._w1_rows_by_expert(d)}
    for i in _LAYERS["moe"]:
        slot_experts = placement.initial_global_assignments[i]
        window = slot_experts[d.expert_offset : d.expert_offset + d.local_experts]
        for name, sources in manifest.items():
            if not name.startswith(f"w.l{i}_moe_fc"):
                continue
            for key, index, _, _ in sources:
                experts = _experts(key)
                if index is not None:
                    assert set(experts) == {window[index[0]]}, (name, index)
                elif len(experts) % _EXPERTS:
                    assert experts == window * (len(experts) // d.local_experts), name
        for row, shape in (("moe_router", (_EXPERTS, 8)), ("moe_router_bias", (_EXPERTS,))):
            ((_, _, _, transform),) = manifest[f"w.l{i}_{row}"]
            src = torch.randn(shape, dtype=torch.bfloat16)
            want = by_expert[row].transform(src, core) if by_expert[row].transform else src
            got = transform(src, core) if transform else src
            assert got.dtype == want.dtype, (i, row)
            assert torch.equal(got, want[torch.tensor(slot_experts)]), (i, row)
    consumed = {W.CKPT_LM_HEAD}
    for sources in manifest.values():
        for key, _, _, _ in sources:
            consumed.update(_keys(key))
    leftover = set(snapshot) - consumed
    expected = W.expected_unconsumed(core, snapshot)
    assert leftover == expected, (sorted(leftover - expected)[:5], sorted(expected - leftover)[:5])


def test_dep16_identity_placement_loads_as_without_one():
    """An identity placement places no layer, and the table reads exactly what it reads without a
    load balancer configuration."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_107__dep16 import (
        weights as W,
    )

    plain = weights_core(W.dims, "dep16", "generation", 3)
    identity = weights_core(
        W.dims, "dep16", "generation", 3, moe_load_balancer=_shifted_placement(shift=0)
    )
    assert not identity.dims.expert_placement
    assert identity.dims == plain.dims
    rows = (*W.w1_rows(plain.dims), *W.w2_rows(plain.dims))
    assert _sources(W, identity, rows) == _sources(W, plain, rows)


@pytest.mark.parametrize(
    "fields, error, named",
    [
        (dict(layer_updates_per_iter=1), ValueError, "layer_updates_per_iter=1"),
        (dict(num_slots=1024), ValueError, "num_slots=1024"),
        (
            dict(layer_updates_per_iter=1, initial_global_assignments=None),
            ValueError,
            "layer_updates_per_iter=1",
        ),
        (dict(num_slots=1024, initial_global_assignments=None), ValueError, "num_slots=1024"),
        (
            dict(
                initial_global_assignments={i: list(range(_EXPERTS)) for i in _LAYERS["moe"]},
                warmup_placement=dict(start_step=0, interval_steps=1),
            ),
            ValueError,
            "warmup_placement",
        ),
        (
            dict(initial_global_assignments={i: [0] * _EXPERTS for i in _LAYERS["moe"]}),
            ValueError,
            "layer 1 is not a permutation",
        ),
        (
            dict(initial_global_assignments={i: list(range(_EXPERTS)) for i in (2, 3)}),
            KeyError,
            "layer_idx 1 not found",
        ),
    ],
    ids=[
        "online",
        "redundant-slots",
        "online-without-assignments",
        "redundant-slots-without-assignments",
        "warmup-placement",
        "not-a-permutation",
        "missing-layer",
    ],
)
def test_dep16_expert_placement_refusals(fields, error, named):
    """The loader refuses a configuration routing refuses (a direct construction bypasses it)."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_107__dep16 import (
        weights as W,
    )
    from tensorrt_llm.llmapi.llm_args import MoeLoadBalancerConfig

    config = MoeLoadBalancerConfig(
        **{
            "num_slots": _EXPERTS,
            "initial_global_assignments": _shifted_placement().initial_global_assignments,
            **fields,
        }
    )
    with pytest.raises(error, match=re.escape(named)):
        weights_core(W.dims, "dep16", "generation", 0, moe_load_balancer=config)


def test_dep16_expert_placement_refuses_a_dynamic_load_balancer():
    """A per-layer dynamic load balancer is refused by mode before any static-placement field is read."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_107__dep16 import (
        weights as W,
    )

    dynamic = SimpleNamespace(mode="per_layer_dynamic", num_slots=1024)
    with pytest.raises(ValueError, match="mode 'per_layer_dynamic'"):
        weights_core(W.dims, "dep16", "generation", 0, moe_load_balancer=dynamic)


def _bridge_stub(monkeypatch):
    """``dims`` asks the dep16 bridge for the weight slots per rank; the bridge's own tests
    (``test_modeling_v2_adaptive_eplb_bridge.py``) cover that. Here it reports the local experts."""
    import sys
    import types

    name = (
        "tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_107__dep16"
        ".adaptive_eplb"
    )
    bridge = types.ModuleType(name)
    bridge.local_slots = lambda role, local_experts, num_experts: local_experts
    monkeypatch.setitem(sys.modules, name, bridge)


@pytest.mark.parametrize("rank", [0, 15])
def test_dep16_generation_server_takes_an_adaptive_load_balancer_as_no_placement(monkeypatch, rank):
    """Adaptive EPLB owns its slots (``adaptive_eplb``): it is no static placement, so the table
    reads exactly what it reads without a load balancer configuration."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_107__dep16 import (
        weights as W,
    )

    _bridge_stub(monkeypatch)
    plain = weights_core(W.dims, "dep16", "generation", rank)
    adaptive = weights_core(
        W.dims,
        "dep16",
        "generation",
        rank,
        moe_load_balancer=SimpleNamespace(mode="adaptive", num_slots=1024),
    )
    assert not adaptive.dims.expert_placement
    assert adaptive.dims == plain.dims
    rows = (*W.w1_rows(plain.dims), *W.w2_rows(plain.dims))
    assert _sources(W, adaptive, rows) == _sources(W, plain, rows)


def test_dep16_context_server_refuses_an_adaptive_load_balancer(monkeypatch):
    """Adaptive EPLB applies to generation servers only: a context server's table is not built
    under it, and does not fall back to a static placement or to none."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_107__dep16 import (
        weights as W,
    )

    _bridge_stub(monkeypatch)
    adaptive = SimpleNamespace(mode="adaptive", num_slots=1024)
    with pytest.raises(ValueError, match="adaptive EPLB applies to generation servers only"):
        weights_core(W.dims, "dep16", "context", 0, moe_load_balancer=adaptive)


@pytest.mark.parametrize("role", ["context", "generation"])
def test_dep16_without_a_load_balancer_has_neither_placement_nor_replica_slots(monkeypatch, role):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_107__dep16 import (
        weights as W,
    )

    _bridge_stub(monkeypatch)
    d = weights_core(W.dims, "dep16", role, 3).dims
    assert not d.expert_placement and d.local_slots == 0


_DEP16 = "tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16"
_CATALOG_EPLB = "tensorrt_llm._torch.modeling_v2.catalog.moe.eplb"
_CATALOG_EPLB_PATH = "tensorrt_llm/_torch/modeling_v2/catalog/moe/eplb.py"


def _source_defs(relpath: str, names: list, namespace: dict) -> dict:
    """Run the top-level definitions ``names`` of the repository file ``relpath`` in ``namespace``."""
    import __future__

    import ast
    from pathlib import Path

    path = Path(__file__).resolve().parents[7] / relpath
    wanted = set(names)
    nodes = []
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted:
            nodes.append(node)
            wanted.discard(node.name)
    assert not wanted, f"{path.name} lacks {sorted(wanted)}"
    module = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    code = compile(module, str(path), "exec", flags=__future__.annotations.compiler_flag)
    exec(code, namespace)  # noqa: S102 - the repository's own source, read from the checkout
    return namespace


def _adaptive_bridge(monkeypatch, config, ep_rank: int = 0):
    """The dep16 bridge's ``local_slots`` and the catalog's adaptive EPLB entry, both read from their
    source, over an engine balancer of ``config`` (set up for EP16): the path ``dims`` takes."""
    import sys
    import types
    import typing

    config.setup(ep_rank=ep_rank, ep_size=16)
    balancer = SimpleNamespace(config=config, num_local_slots=config.num_local_slots)
    catalog = types.ModuleType(_CATALOG_EPLB)
    catalog.__dict__.update(
        get_moe_load_balancer=lambda: balancer,
        Any=object,
        Optional=object,
        NamedTuple=typing.NamedTuple,
        torch=torch,
    )
    _source_defs(_CATALOG_EPLB_PATH, ["adaptive_eplb_balancer"], catalog.__dict__)
    monkeypatch.setitem(sys.modules, _CATALOG_EPLB, catalog)
    name = f"{_FAMILY}.kimi_k31_pro_nvfp4__sm_107__dep16.adaptive_eplb"
    bridge = types.ModuleType(name)
    bridge.__dict__.update(Any=object, Optional=object)
    _source_defs(
        f"{_DEP16}/adaptive_eplb.py", ["adaptive_balancer", "local_slots"], bridge.__dict__
    )
    monkeypatch.setitem(sys.modules, name, bridge)


def _adaptive_config(num_slots: int, balance: str):
    from tensorrt_llm.llmapi.llm_args import MoeAdaptiveLoadBalancerConfig

    return MoeAdaptiveLoadBalancerConfig(num_slots=num_slots, balance=balance)


@pytest.mark.parametrize("balance", ["on", "off"])
def test_dep16_refuses_fewer_slots_than_experts_also_when_balancing_is_off(monkeypatch, balance):
    """512 slots cannot hold 896 experts: the generic stack refuses it when it registers a layer,
    and so does dep16's table, with ``balance`` off too (where it registers no layer)."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_107__dep16 import (
        weights as W,
    )

    config = _adaptive_config(512, balance)
    _adaptive_bridge(monkeypatch, config)
    with pytest.raises(ValueError, match="must be at least `num_experts`"):
        weights_core(W.dims, "dep16", "generation", 0, moe_load_balancer=config)


@pytest.mark.parametrize(
    "num_slots, balance, slots",
    [(896, "off", 56), (960, "off", 56), (960, "on", 60)],
    ids=["896-off", "960-off", "960-on"],
)
def test_dep16_weight_slots_per_rank_under_adaptive_eplb(monkeypatch, num_slots, balance, slots):
    """``balance: off`` holds the 56 home experts per rank, whatever ``num_slots`` (no replica slot
    is allocated); ``on`` holds ``num_slots / 16``. The routed-expert planes have that many slots."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_107__dep16 import (
        weights as W,
    )

    config = _adaptive_config(num_slots, balance)
    _adaptive_bridge(monkeypatch, config, ep_rank=3)
    d = weights_core(W.dims, "dep16", "generation", 3, moe_load_balancer=config).dims
    assert (d.local_slots or d.local_experts) == slots and d.local_experts == 56
    planes = {row.name: row for row in W.w2_rows(d)}
    for name in ("moe_fc1_w", "moe_fc1_s", "moe_fc2_w", "moe_fc2_s", "moe_fc31_alpha"):
        assert planes[name].shape(d)[0] == slots, name


_PLANES = ("fc1_w", "fc1_s", "fc2_w", "fc2_s", "fc31_alpha", "fc2_alpha", "fc1_norm_const")


def _small_expert_checkpoint(W, core, rows) -> dict:
    """A checkpoint of every key the rows read, at the core's (small) widths: each expert's tensors
    hold a value of their own, its ``weight_scale_2`` is the expert id plus a half, and every
    ``input_scale`` is 1, as the ModelOpt export stores it."""
    d = core.dims
    shapes = {
        ("w1", "weight"): (d.moe_inter, d.latent // 2),
        ("w3", "weight"): (d.moe_inter, d.latent // 2),
        ("w1", "weight_scale"): (d.moe_inter, d.latent // 16),
        ("w3", "weight_scale"): (d.moe_inter, d.latent // 16),
        ("w2", "weight"): (d.latent, d.moe_inter // 2),
        ("w2", "weight_scale"): (d.latent, d.moe_inter // 16),
    }
    offset = {"w1": 1, "w2": 2, "w3": 3}
    weights = {}
    for sources in W.manifest(core, rows).values():
        for key, _, _, _ in sources:
            for k in _keys(key):
                e, w, kind = re.search(r"\.experts\.(\d+)\.(w\d)\.(\w+)$", k).groups()
                if kind == "input_scale":
                    weights[k] = torch.tensor(1.0)
                elif kind == "weight_scale_2":
                    weights[k] = torch.tensor(int(e) + 0.5)
                else:
                    value = (int(e) % 60) * 4 + offset[w]
                    weights[k] = torch.full(shapes[(w, kind)], value, dtype=torch.uint8)
    return weights


@pytest.mark.parametrize("rank", [0, 15])
def test_dep16_checkpoint_fills_the_home_slots_and_zeroes_the_replica_tail(monkeypatch, rank):
    """Under adaptive EPLB at 960 slots (60 per rank) the seven slot planes have 56 home slots and
    4 replica slots: the checkpoint fills each home slot with its expert, the per-slot scalars
    included (not the whole plane), and the replica tail of every plane is zeroed over whatever the
    allocation held."""
    import sys
    import types

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_107__dep16 import (
        weights as W,
    )

    name = f"{_FAMILY}.kimi_k31_pro_nvfp4__sm_107__dep16.adaptive_eplb"
    bridge = types.ModuleType(name)
    bridge.local_slots = lambda role, local_experts, num_experts: 60
    monkeypatch.setitem(sys.modules, name, bridge)
    adaptive = SimpleNamespace(mode="adaptive", num_slots=960)
    core = weights_core(W.dims, "dep16", "generation", rank, moe_load_balancer=adaptive)
    # One MoE layer at small routed widths: the slot layout is the same, the planes are small.
    core.dims = d = core.dims._replace(moe_layers=(1,), moe_inter=64, latent=128)
    assert (d.local_slots, d.local_experts) == (60, 56)
    rows = tuple(row for row in W.w2_rows(d) if row.name.removeprefix("moe_") in _PLANES)
    assert len(rows) == len(_PLANES)
    declared = W.declare(d, rows)
    for param in declared.values():
        param.data.fill_(0xAB if param.dtype == torch.uint8 else 7.0)
    params = {f"w.{key}": param for key, param in declared.items()}
    weights = _small_expert_checkpoint(W, core, rows)
    W.fill_table(core, weights, rows, params)

    plane = {p: declared[f"l1_moe_{p}"].data for p in _PLANES}
    key = "language_model.model.layers.1.block_sparse_moe.experts.{e}.{w}.{kind}"
    for slot in range(56):
        e = d.expert_offset + slot

        def ckpt(w, kind, e=e):
            return weights[key.format(e=e, w=w, kind=kind)]

        gate_up = (ckpt("w1", "weight"), ckpt("w3", "weight"))
        assert torch.equal(plane["fc1_w"][slot], W._expert_fc1_w(gate_up, core)), slot
        scales = (ckpt("w1", "weight_scale"), ckpt("w3", "weight_scale"))
        assert torch.equal(plane["fc1_s"][slot], W._expert_fc1_s(scales, core)), slot
        assert torch.equal(plane["fc2_w"][slot], ckpt("w2", "weight")), slot
        down = W._expert_swizzled(ckpt("w2", "weight_scale"), core)
        assert torch.equal(plane["fc2_s"][slot], down), slot
        assert float(plane["fc31_alpha"][slot]) == pytest.approx(e + 0.5, rel=1e-6)
        assert float(plane["fc2_alpha"][slot]) == pytest.approx(e + 0.5, rel=1e-6)
        assert float(plane["fc1_norm_const"][slot]) == 1.0
    for p in _PLANES:
        assert not plane[p][56:].any(), f"{p}: replica slots not zeroed"

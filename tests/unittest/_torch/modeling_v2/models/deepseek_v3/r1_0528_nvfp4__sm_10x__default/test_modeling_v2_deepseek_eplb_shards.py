# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deepseek default target's per-rank weight shares under static EPLB, checked on the CPU.

Under static EPLB a rank holds a contiguous range of expert slots, and each slot holds the
expert the load balancer's placement puts there, possibly an expert another slot also holds.
The checks reuse the shares test's synthetic checkpoint and its world-size-1 oracle
(``test_modeling_v2_deepseek_default_shards``): the slots tile every expert of every routed
layer, and ``load`` fills each slot with exactly the oracle's tensors for its expert, reading
each expert once per slot that holds it.
"""

from __future__ import annotations

import inspect
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from test_modeling_v2_deepseek_default_shards import (
    _TINY,
    _WS1,
    _Checkpoint,
    _default_core,
    _layout_id,
    _mapping,
    _tiny_keys,
)
from torch import nn

from tensorrt_llm._torch.modeling_v2.catalog.moe import trtllm_gen_nvfp4_moe as nvfp4_op
from tensorrt_llm._torch.modeling_v2.models.deepseek_v3 import routing
from tensorrt_llm._torch.modeling_v2.models.deepseek_v3.r1_0528_nvfp4__sm_10x__default import (  # noqa: E501
    modeling as M,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v3.r1_0528_nvfp4__sm_10x__default import (
    weights as D,
)
from tensorrt_llm.llmapi.llm_args import MoeLoadBalancerConfig

pytestmark = pytest.mark.cpu_only

_EPLB_LAYOUTS = sorted(routing._EPLB_LAYOUTS)


def _placement(layer: int, num_experts: int, ep_size: int, spare: int) -> list[int]:
    """A placement unlike the default one: the experts shuffled per layer, then `spare`
    more slots a rank holding other experts again -- on rank 0 a second copy of an expert
    it already holds."""
    order = torch.randperm(num_experts, generator=torch.Generator().manual_seed(layer)).tolist()
    per_rank = num_experts // ep_size
    out = []
    for rank in range(ep_size):
        own = order[rank * per_rank : (rank + 1) * per_rank]
        extra = [order[(rank * per_rank + per_rank + k) % num_experts] for k in range(spare)]
        if rank == 0:
            extra[0] = own[0]
        out += own + extra
    return out


def _eplb_core(layout, rank: int, cfg, mtp: bool, spare: int = 2):
    """`_default_core` under static EPLB: the config names the architecture the engine
    balances, and the load balancer config places the experts of every routed layer."""
    ep = layout[3]
    layers = range(cfg.first_k_dense_replace, cfg.num_hidden_layers + int(mtp))
    assignments = {i: _placement(i, cfg.n_routed_experts, ep, spare) for i in layers}
    pretrained = SimpleNamespace(**vars(cfg), architectures=["DeepseekV3ForCausalLM"])
    core = SimpleNamespace(
        model_config=SimpleNamespace(
            pretrained_config=pretrained,
            mapping=_mapping(layout, rank),
            torch_dtype=torch.bfloat16,
            spec_config=object() if mtp else None,
            moe_load_balancer=MoeLoadBalancerConfig(
                num_slots=cfg.n_routed_experts + ep * spare,
                initial_global_assignments=assignments,
            ),
        )
    )
    core.dims = D.MODEL_WEIGHTS.dims(core)
    return core, assignments


@pytest.mark.parametrize("layout", _EPLB_LAYOUTS, ids=_layout_id)
def test_eplb_slots_hold_the_placed_experts(layout):
    """Rank r holds slots [r * S, (r + 1) * S) of every routed layer, S = num_slots / ep,
    and each slot the expert the placement puts there; together the ranks hold every
    expert of every layer, the MTP layer's included."""
    cfg = SimpleNamespace(**_TINY)
    ep = layout[3]
    held: dict = {}
    for rank in range(layout[0]):
        core, assignments = _eplb_core(layout, rank, cfg, mtp=True)
        d = core.dims
        local = (cfg.n_routed_experts + 2 * ep) // ep
        assert (d.eplb, d.num_slots, d.local_slots, d.slot_offset) == (
            "static",
            local * ep,
            local,
            rank * local,
        )
        for i, placement in assignments.items():
            mine = tuple(placement[rank * local : (rank + 1) * local])
            assert d.slots[i].slot_experts == mine, (layout, rank, i)
            held.setdefault(i, set()).update(mine)
    assert all(experts == set(range(cfg.n_routed_experts)) for experts in held.values())


@pytest.mark.parametrize("mtp", [False, True], ids=["no_mtp", "mtp"])
@pytest.mark.parametrize("layout", _EPLB_LAYOUTS, ids=_layout_id)
def test_eplb_load_fills_every_slot_with_its_expert(layout, mtp, monkeypatch):
    """`load` under static EPLB: coverage holds both ways, a rank reads each expert's
    tensors once per slot that holds it and no expert it does not hold, and every slot
    holds exactly what the world-size-1 table, which has no EPLB, loads for that slot's
    expert."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda *a, **k: None)
    cfg = SimpleNamespace(**_TINY)
    keys = _tiny_keys(cfg)
    oracle = _default_core(_WS1, 0, cfg, mtp)
    oracle.manifest = D.MODEL_WEIGHTS.manifest(oracle)
    for rank in range(layout[0]):
        core, assignments = _eplb_core(layout, rank, cfg, mtp)
        d = core.dims
        core.w = D.MODEL_WEIGHTS.declare(d)
        lm_head = nn.Parameter(torch.empty(cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16))
        params = [("lm_head.weight", lm_head)] + [(f"model.w.{k}", p) for k, p in core.w.items()]
        model = SimpleNamespace(
            model=core, lm_head=SimpleNamespace(weight=lm_head), named_parameters=lambda: params
        )
        ckpt = _Checkpoint(cfg, keys)
        D.MODEL_WEIGHTS.load(model, ckpt)

        reads = Counter(k for k, _, _ in ckpt.reads)
        for i in assignments:
            mine = d.slots[i].slot_experts
            names = (
                ("fc1_w", "fc1_s", "fc2_w", "fc2_s")
                if i < cfg.num_hidden_layers
                else ("fc1", "fc2")
            )
            for e in range(cfg.n_routed_experts):
                key = f"model.layers.{i}.mlp.experts.{e}.down_proj.weight"
                assert reads[key] == mine.count(e), (layout, rank, i, e)
            for slot, e in enumerate(mine):
                for name in names:
                    ckpt_key, _, cut, transform = oracle.manifest[f"l{i}_{name}"][e]
                    want = D.MODEL_WEIGHTS.read(_Checkpoint(cfg), ckpt_key, cut, transform, oracle)
                    assert torch.equal(core.w[f"l{i}_{name}"][slot], want), (rank, i, slot, name)


@pytest.fixture
def nvfp4_layer():
    """A routed R1 layer whose first rank holds an expert twice in a shuffled placement."""
    cfg = SimpleNamespace(
        **_TINY, num_experts_per_tok=2, n_group=2, topk_group=1, routed_scaling_factor=2.5
    )
    core, _ = _eplb_core(_EPLB_LAYOUTS[0], 0, cfg, mtp=True)
    i = cfg.first_k_dense_replace
    core.w = D.MODEL_WEIGHTS.declare(core.dims)
    core.eplb_layers = {}
    for j in range(cfg.num_hidden_layers):
        core.w[f"l{j}_mlp_isc1"].fill_(0.25)
        core.w[f"l{j}_mlp_isc2"].fill_(0.5)
        core.w[f"l{j}_mlp_ws2_1"].fill_(1.0)
        core.w[f"l{j}_mlp_ws2_2"].fill_(1.0)
    expert_scales = torch.arange(1, cfg.n_routed_experts + 1, dtype=torch.float32)
    for j in range(i, cfg.num_hidden_layers):
        core.w[f"l{j}_e_ws2_1"].copy_(expert_scales)
        core.w[f"l{j}_e_ws2_1_up"].copy_(expert_scales + 2.0)
        core.w[f"l{j}_e_isc2"].fill_(0.5)
        core.w[f"l{j}_e_ws2_2"].copy_(expert_scales)
    return core, i, M._layer_views(core)


def test_nvfp4_layer_binds_final_slot_scales_and_uses_shared_launcher(nvfp4_layer, monkeypatch):
    core, i, layers = nvfp4_layer
    layer = layers[i]
    weights = layer.moe
    slot_experts = core.dims.slots[i].slot_experts
    assert slot_experts != tuple(sorted(slot_experts))
    assert len(set(slot_experts)) < len(slot_experts)
    assert len(layers) == core.dims.num_layers and all(item.moe is None for item in layers[:i])
    assert weights is not None
    assert weights.fc1_weight is core.w[f"l{i}_fc1_w"]
    assert weights.fc2_weight is core.w[f"l{i}_fc2_w"]
    assert weights.fc1_weight_scale.data_ptr() == core.w[f"l{i}_fc1_s"].data_ptr()
    assert weights.fc2_weight_scale.data_ptr() == core.w[f"l{i}_fc2_s"].data_ptr()
    expected = torch.tensor(slot_experts, dtype=torch.float32) + 1
    torch.testing.assert_close(weights.fc1_quant_scale, torch.tensor([4.0]))
    torch.testing.assert_close(weights.fc1_gate_alpha, expected * 0.25)
    torch.testing.assert_close(weights.fc1_scale_c, (expected + 2.0) * 0.5)
    torch.testing.assert_close(weights.fc2_alpha, expected * 0.5)

    d = core.dims
    hidden = torch.empty(1, d.hidden, dtype=torch.bfloat16)
    x_fp4 = torch.empty(1, d.hidden // 2, dtype=torch.uint8)
    x_sf = torch.empty(d.hidden // 16, dtype=torch.uint8)
    topk_weights = torch.tensor([[0.5, 0.5]])
    expert_ids = torch.tensor([[0, 1]], dtype=torch.int32)
    slot_ids = torch.tensor([[d.slot_offset + 1, d.slot_offset]], dtype=torch.int32)

    def quantize(chunk, scale, sf_vec, use_ue8m0, swizzled):
        assert chunk.data_ptr() == hidden.data_ptr()
        assert scale is weights.fc1_quant_scale
        assert (sf_vec, use_ue8m0, swizzled) == (16, False, False)
        return x_fp4, x_sf

    @contextmanager
    def map_experts_to_slots(eplb, ids):
        assert ids is expert_ids and eplb is layer.eplb
        yield slot_ids, None

    launch_sig = inspect.signature(nvfp4_op.launcher.run_fp4_block_scale_moe)
    launch_calls = []

    def launch(*args, **kwargs):
        launch_calls.append((args, kwargs, launch_sig.bind(*args, **kwargs).arguments))
        return [hidden]

    monkeypatch.setattr(M, "cublas_mm", lambda *_: None)
    monkeypatch.setattr(M, "noaux_tc_op", lambda *_: (topk_weights, expert_ids))
    monkeypatch.setattr(M, "eplb_call", map_experts_to_slots)
    monkeypatch.setattr(M, "fp4_quantize", quantize)
    monkeypatch.setattr(nvfp4_op.launcher, "run_fp4_block_scale_moe", launch)
    assert M._experts(core, layer, hidden) is hidden
    [(args, kwargs, bound)] = launch_calls
    assert not kwargs
    assert args[:2] == (None, None)
    assert bound["hidden_states"] is x_fp4
    assert (
        bound["hidden_states_scale"].dtype == torch.float8_e4m3fn
        and bound["hidden_states_scale"].data_ptr() == x_sf.data_ptr()
    )
    assert (
        bound["gemm1_weights"] is weights.fc1_weight
        and bound["output1_scale_scalar"] is weights.fc1_scale_c
        and bound["output1_scale_gate_scalar"] is weights.fc1_gate_alpha
    )
    assert bound["num_experts"] == d.num_slots
    assert (bound["local_expert_offset"], bound["local_num_experts"]) == (
        d.slot_offset,
        d.local_slots,
    )
    assert bound["do_finalize"] is True
    assert bound["topk_ids"] is slot_ids and bound["topk_weights"] is topk_weights


@pytest.mark.parametrize("width", [384, 640, 896])
def test_nvfp4_op_rejects_unsupported_physical_fc1_width(nvfp4_layer, width):
    _, i, layers = nvfp4_layer
    weights = layers[i].moe
    assert weights is not None
    bad = replace(weights, fc1_weight=torch.empty(1, 128, width // 2, dtype=torch.uint8))
    with pytest.raises(AssertionError, match="multiple of 256"):
        _validate_op(bad, torch.empty(2, 128, dtype=torch.uint8))


def test_nvfp4_op_rejects_noncontiguous_operand(nvfp4_layer):
    _, i, layers = nvfp4_layer
    weights = layers[i].moe
    assert weights is not None
    activation = torch.empty(128, 2, dtype=torch.uint8).t()
    with pytest.raises(AssertionError, match="x_fp4 must be contiguous"):
        _validate_op(weights, activation)
    bad = replace(weights, fc1_weight_scale=weights.fc1_weight_scale.transpose(-2, -1))
    with pytest.raises(AssertionError, match="contiguous"):
        _validate_op(bad, activation.contiguous())


def _validate_op(weights, x_fp4):
    nvfp4_op.trtllm_gen_nvfp4_moe.is_valid(
        x_fp4,
        torch.empty(32, dtype=torch.float8_e4m3fn),
        weights,
        num_global_slots=8,
        local_slot_offset=0,
        top_k=2,
        act_type=0,
        routing_method_type=1,
        topk_slot_ids=torch.empty(2, 2, dtype=torch.int32),
        topk_weights=torch.empty(2, 2),
    )

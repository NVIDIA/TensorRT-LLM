# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the sm_103 DEP4 context ModelCore: routing, expert placement and the producer's layer checks.

Routing gives the ModelCore only the disaggregated context server on 4 GB300 GPUs (attention DP, EP4 MEGAMOE_CUTEDSL,
NVFP4 KV and index-K caches, the fused QKV and index projection, no speculative decoding) and refuses one changed
value per rule with its reason. The same layout on sm_107 still routes to the sm_107 ModelCore.
"""

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.minimax_m3 import routing
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep4ctx import (  # noqa: E501
    expert_placement,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep4ctx.msa_ctx import (  # noqa: E501
    producer,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only

_SM103 = (10, 3)
_SM107 = (10, 7)
_DEP4 = dict(world_size=4, tp_size=4, moe_tp_size=1, moe_ep_size=4, enable_attention_dp=True)
_FAMILY = "tensorrt_llm._torch.modeling_v2.models.minimax_m3"
_DEP4CTX_MODULE = f"{_FAMILY}.minimax_m3_1_flash_nvfp4__sm_103__dep4ctx.modeling"
_SM107_DEP_MODULE = f"{_FAMILY}.minimax_m3_1_flash_nvfp4__sm_107__dep.modeling"


def _sparse(**overrides):
    fields = dict(
        implementation="msa",
        indexer_kv_dtype="nvfp4",
        fuse_qkv_index_projection=True,
        sparse_disable_index_value=True,
    )
    fields.update(overrides)
    return SimpleNamespace(get_kv_cache_offload_config=lambda: None, **fields)


def _deployment(
    mapping_kwargs=None, moe_backend="MEGAMOE_CUTEDSL", spec_config=None, transceiver=True
):
    text_config = SimpleNamespace(
        num_hidden_layers=60,
        hidden_size=6144,
        num_local_experts=128,
        intermediate_size=3072,
        num_attention_heads=64,
        num_key_value_heads=4,
        moe_layer_freq=[0] * 3 + [1] * 57,
        qk_norm_type="per_head",
        use_gemma_norm=True,
    )
    model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(text_config=text_config),
        mapping=Mapping(**(mapping_kwargs or _DEP4)),
        spec_config=spec_config,
        moe_backend=moe_backend,
    )
    llm_args = SimpleNamespace(
        sparse_attention_config=_sparse(),
        cache_transceiver_config=SimpleNamespace(backend="NIXL") if transceiver else None,
    )
    return model_config, llm_args


@pytest.fixture
def m31_checkpoint(monkeypatch):
    """The M3.1-Flash checkpoint facts, an NVFP4 KV cache, the context role, and stand-in ModelCore modules."""
    monkeypatch.setattr(routing, "_quant_algo", lambda pretrained_config: QuantAlgo.MXFP8)
    monkeypatch.setattr(routing, "_m31_mismatch", lambda *args: None)
    monkeypatch.setattr(routing, "engine_kv_cache_quant_algo", lambda *args: QuantAlgo.NVFP4)
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    for name, cls in (
        (_DEP4CTX_MODULE, "ModelingV2MiniMaxM31FlashNvfp4Sm103Dep4ctx"),
        (_SM107_DEP_MODULE, "ModelingV2MiniMaxM31FlashNvfp4Sm107Dep"),
    ):
        module = types.ModuleType(name)
        setattr(module, cls, type(cls, (), {}))
        monkeypatch.setitem(sys.modules, name, module)


def test_topology():
    assert routing._m31_sm103_dep4ctx_topology(Mapping(**_DEP4))
    assert not routing._m31_sm103_dep4ctx_topology(
        Mapping(**dict(_DEP4, enable_attention_dp=False))
    )
    assert not routing._m31_sm103_dep4ctx_topology(
        Mapping(world_size=8, tp_size=8, moe_tp_size=1, moe_ep_size=8, enable_attention_dp=True)
    )


def test_the_deployment_is_admitted(m31_checkpoint):
    model_config, llm_args = _deployment()
    target = routing.route(model_config, llm_args, _SM103)
    assert target.__name__ == "ModelingV2MiniMaxM31FlashNvfp4Sm103Dep4ctx"


@pytest.mark.parametrize(
    "change, reason",
    [
        (dict(moe_backend="CUTLASS"), "MoE backend CUTLASS"),
        (dict(spec_config=SimpleNamespace()), "speculative decoding"),
        (dict(transceiver=False), "not the context server"),
    ],
    ids=["moe_backend", "speculation", "aggregated"],
)
def test_other_engine_choices_are_refused(m31_checkpoint, change, reason):
    model_config, llm_args = _deployment(**change)
    with pytest.raises(NoTarget, match=reason):
        routing.route(model_config, llm_args, _SM103)


@pytest.mark.parametrize(
    "change, reason",
    [
        (dict(implementation="triton"), "implementation other than msa"),
        (dict(indexer_kv_dtype="fp8"), "index-K cache other than NVFP4"),
        (dict(fuse_qkv_index_projection=False), "fused QKV and index projection"),
        (dict(sparse_disable_index_value=False), "index values on"),
    ],
    ids=["implementation", "index_k_dtype", "fused_projection", "index_values"],
)
def test_other_sparse_attention_is_refused(m31_checkpoint, change, reason):
    model_config, llm_args = _deployment()
    llm_args.sparse_attention_config = _sparse(**change)
    with pytest.raises(NoTarget, match=reason):
        routing.route(model_config, llm_args, _SM103)


def test_the_generation_role_is_refused(m31_checkpoint, monkeypatch):
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
    model_config, llm_args = _deployment()
    with pytest.raises(NoTarget, match="not the context server"):
        routing.route(model_config, llm_args, _SM103)


@pytest.mark.parametrize(
    "field, value, reason",
    [
        ("moe_layer_freq", [0] * 4 + [1] * 56, "MoE layers other than 3-59"),
        ("qk_norm_type", "per_layer", "qk_norm_type other than per_head"),
        ("use_gemma_norm", False, "Gemma RMSNorm"),
    ],
    ids=["moe_layers_4_59", "per_layer_qk_norm", "plain_qk_norm"],
)
def test_other_checkpoint_layouts_are_refused(m31_checkpoint, field, value, reason):
    model_config, llm_args = _deployment()
    setattr(model_config.pretrained_config.text_config, field, value)
    with pytest.raises(NoTarget, match=reason):
        routing.route(model_config, llm_args, _SM103)


def test_another_kv_cache_is_refused(m31_checkpoint, monkeypatch):
    monkeypatch.setattr(routing, "engine_kv_cache_quant_algo", lambda *args: QuantAlgo.FP8)
    model_config, llm_args = _deployment()
    with pytest.raises(NoTarget, match="KV cache other than NVFP4"):
        routing.route(model_config, llm_args, _SM103)


def test_sm107_keeps_its_dep_generation_target(m31_checkpoint):
    model_config, llm_args = _deployment()
    target = routing.route(model_config, llm_args, _SM107)
    assert target.__name__ == "ModelingV2MiniMaxM31FlashNvfp4Sm107Dep"


_LAYER = 3
_PREFIX = f"language_model.model.layers.{_LAYER}.block_sparse_moe"


def test_experts_and_router_rows_move_to_their_slots():
    """Slot `s` of a placed layer holds expert `SLOT_EXPERTS[layer][s]` in the expert weights and router rows."""
    weights = {
        f"{_PREFIX}.experts.{expert}.{tensor}": torch.full((2,), float(expert))
        for expert in range(expert_placement.NUM_EXPERTS)
        for tensor in ("w1.weight", "w2.weight_scale")
    }
    experts = torch.arange(expert_placement.NUM_EXPERTS, dtype=torch.float32)
    weights[f"{_PREFIX}.gate.weight"] = experts.unsqueeze(1).repeat(1, 4)
    weights[f"{_PREFIX}.e_score_correction_bias"] = experts.clone()
    weights["language_model.model.layers.0.mlp.gate_up_proj.weight"] = torch.zeros(3)
    count = len(weights)

    order = [float(e) for e in expert_placement.SLOT_EXPERTS[_LAYER]]
    placed = expert_placement.permute_expert_weights(weights)
    for slot, expert in enumerate(order):
        for tensor in ("w1.weight", "w2.weight_scale"):
            assert placed[f"{_PREFIX}.experts.{slot}.{tensor}"][0].item() == expert
    assert placed[f"{_PREFIX}.gate.weight"][:, 0].tolist() == order
    assert placed[f"{_PREFIX}.e_score_correction_bias"].tolist() == order
    assert torch.equal(
        placed["language_model.model.layers.0.mlp.gate_up_proj.weight"], torch.zeros(3)
    )
    assert len(placed) == count


class _DeviceTensor:
    """The tensor attributes `producer.resolve` reads, for a tensor on the GPU."""

    def __init__(self, shape, dtype):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.is_cuda = True

    def is_contiguous(self):
        return True

    def dim(self):
        return len(self.shape)

    def numel(self):
        count = 1
        for size in self.shape:
            count *= size
        return count


def _norm():
    return SimpleNamespace(variance_epsilon=1e-6, weight=_DeviceTensor((128,), torch.bfloat16))


def _attention_layer():
    return SimpleNamespace(
        layer_idx=3,
        num_heads=64,
        num_key_value_heads=4,
        sparse_num_index_heads=4,
        head_dim=128,
        sparse_index_dim=128,
        enable_fused_qkv_index_projection=True,
        main_kv_is_nvfp4=True,
        attn=SimpleNamespace(indexer_kv_dtype="nvfp4"),
        use_gemma_norm=True,
        pos_embd_params=SimpleNamespace(is_neox=True, rope=SimpleNamespace(dim=64)),
        rotary_emb=SimpleNamespace(rotary_cos_sin=_DeviceTensor((4096, 2, 32), torch.float32)),
        q_norm=_norm(),
        k_norm=_norm(),
        index_q_norm=_norm(),
        index_k_norm=_norm(),
        qkv_proj=SimpleNamespace(inv_kv_scales=_DeviceTensor((3,), torch.float32)),
    )


def _set_index_k_epsilon(layer):
    layer.index_k_norm.variance_epsilon = 1e-5


def _set_head_dim(layer):
    layer.head_dim = 64


def _set_rope_dim(layer):
    layer.pos_embd_params.rope.dim = 128


def _set_kv_scale_dtype(layer):
    layer.qkv_proj.inv_kv_scales = _DeviceTensor((3,), torch.bfloat16)


@pytest.mark.parametrize(
    "change, problem",
    [
        (_set_index_k_epsilon, "different RMSNorm epsilons"),
        (_set_head_dim, "head_dim / index dim other than 128"),
        (_set_rope_dim, "RoPE dimension other than 64"),
        (_set_kv_scale_dtype, "no contiguous FP32 KV quantization scales"),
    ],
    ids=["epsilon", "head_dim", "rope_dim", "kv_scale"],
)
def test_producer_refuses_another_layer_geometry(change, problem):
    layer = _attention_layer()
    change(layer)
    with pytest.raises(ValueError, match="layer 3") as error:
        producer.resolve(layer)
    assert problem in str(error.value)

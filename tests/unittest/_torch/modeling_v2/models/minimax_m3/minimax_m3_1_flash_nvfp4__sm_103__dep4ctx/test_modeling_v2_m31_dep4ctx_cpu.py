# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the sm_103 DEP4 context ModelCore: routing, expert placement and the producer's layer checks.

Routing gives the ModelCore only the disaggregated context server on 4 GB300 GPUs (attention DP, EP4 MEGAMOE_CUTEDSL,
NVFP4 KV and index-K caches, the fused QKV and index projection, no speculative decoding) and refuses one changed
value per rule with its reason. The same layout on sm_107 still routes to the sm_107 ModelCore.
"""

import os
import stat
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
    private_files,
    producer,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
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
        sparse_topk_blocks=16,
        sparse_init_blocks=0,
        sparse_local_blocks=1,
        sparse_index_dim=128,
        sparse_num_index_heads=4,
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
        head_dim=128,
        rotary_dim=64,
        rope_theta=10_000_000,
        sparse_attention_config={
            "use_sparse_attention": True,
            "sparse_attention_freq": [1] * 60,
            "sparse_index_dim": 128,
            "sparse_num_index_heads": 4,
        },
    )
    quantization_config = {"moe_quant_algo": "NVFP4", "moe_quant_format": "nvfp4-pack-quantized"}
    model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            text_config=text_config, quantization_config=quantization_config
        ),
        mapping=Mapping(**(mapping_kwargs or _DEP4)),
        spec_config=spec_config,
        moe_backend=moe_backend,
        moe_load_balancer=None,
    )
    llm_args = SimpleNamespace(
        sparse_attention_config=_sparse(),
        cache_transceiver_config=SimpleNamespace(backend="NIXL") if transceiver else None,
    )
    return model_config, llm_args


@pytest.fixture
def m31_checkpoint(monkeypatch):
    """The checkpoint's declared MXFP8 quantization, an NVFP4 KV cache, the context role, and stand-in ModelCore
    modules. Routing classifies the rest of the checkpoint (RoPE base, sparse layers, expert format) itself."""
    monkeypatch.setattr(routing, "_quant_algo", lambda pretrained_config: QuantAlgo.MXFP8)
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
        (
            dict(spec_config=SimpleNamespace()),
            "speculative decoding, which this context worker does not run",
        ),
        (dict(transceiver=False), "not the context server"),
    ],
    ids=["moe_backend", "speculation", "aggregated"],
)
def test_other_engine_choices_are_refused(m31_checkpoint, change, reason):
    model_config, llm_args = _deployment(**change)
    with pytest.raises(NoTarget, match=reason):
        routing.route(model_config, llm_args, _SM103)


def test_an_expert_load_balancer_is_refused(m31_checkpoint):
    model_config, llm_args = _deployment()
    model_config.moe_load_balancer = SimpleNamespace(num_slots=128)
    with pytest.raises(NoTarget, match="an expert load balancer"):
        routing.route(model_config, llm_args, _SM103)


@pytest.mark.parametrize(
    "change, reason",
    [
        (dict(implementation="triton"), "implementation other than msa"),
        (dict(indexer_kv_dtype="fp8"), "index-K cache other than NVFP4"),
        (dict(fuse_qkv_index_projection=False), "no fused QKV and index projection"),
        (dict(sparse_disable_index_value=False), "index values on"),
        (dict(sparse_topk_blocks=8), "sparse_local_blocks 8 / 0 / 1, not 16 / 0 / 1"),
        (dict(sparse_init_blocks=1), "sparse_local_blocks 16 / 1 / 1, not 16 / 0 / 1"),
        (dict(sparse_local_blocks=2), "sparse_local_blocks 16 / 0 / 2, not 16 / 0 / 1"),
        (dict(sparse_index_dim=64), "sparse_index_dim 64, not 128"),
        (dict(sparse_num_index_heads=8), "sparse_num_index_heads 8, not one per KV head"),
    ],
    ids=[
        "implementation",
        "index_k_dtype",
        "fused_projection",
        "index_values",
        "topk",
        "init_blocks",
        "local_blocks",
        "index_dim",
        "index_heads",
    ],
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
        ("moe_layer_freq", [0] * 3 + [1] * 57 + [0], "moe_layer_freq of 61 entries"),
        ("qk_norm_type", "per_layer", "qk_norm_type other than per_head"),
        ("use_gemma_norm", False, "Gemma RMSNorm"),
        ("head_dim", 64, "head_dim 64, not 128"),
        ("rotary_dim", 128, "RoPE dimension 128, not 64"),
        ("sparse_attention_config", dict(sparse_index_dim=64), "checkpoint sparse_index_dim 64"),
    ],
    ids=[
        "moe_layers_4_59",
        "moe_layer_freq_length",
        "per_layer_qk_norm",
        "plain_qk_norm",
        "head_dim",
        "rope_dim",
        "index_dim",
    ],
)
def test_other_checkpoint_layouts_are_refused(m31_checkpoint, field, value, reason):
    model_config, llm_args = _deployment()
    text_config = model_config.pretrained_config.text_config
    if isinstance(value, dict):
        value = {**getattr(text_config, field), **value}
    setattr(text_config, field, value)
    with pytest.raises(NoTarget, match=reason):
        routing.route(model_config, llm_args, _SM103)


def test_another_kv_cache_is_refused(m31_checkpoint, monkeypatch):
    monkeypatch.setattr(routing, "engine_kv_cache_quant_algo", lambda *args: QuantAlgo.FP8)
    model_config, llm_args = _deployment()
    with pytest.raises(NoTarget, match="KV cache other than NVFP4"):
        routing.route(model_config, llm_args, _SM103)


def test_rope_dim_follows_rope_params():
    """The RoPE dim routing checks is the one `RopeParams.from_config` builds."""
    config = SimpleNamespace(head_dim=128, rope_parameters={"partial_rotary_factor": 0.5})
    assert routing._rope_dim(config) == 64
    assert routing._rope_dim(SimpleNamespace(head_dim=128, rotary_dim=64)) == 64
    assert routing._rope_dim(SimpleNamespace(head_dim=128)) == 128


def test_sm107_keeps_its_dep_generation_target(m31_checkpoint, monkeypatch):
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    monkeypatch.setattr(op, "IS_MEGAMOE_OP_AVAILABLE", True)
    monkeypatch.setenv("TRTLLM_M3_KV_POOL_ZERO_INIT", "1")
    model_config, llm_args = _deployment()
    model_config.lora_config = None
    model_config.quant_config = QuantConfig(quant_algo=QuantAlgo.MXFP8)
    experts = QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16)
    model_config.quant_config_dict = {
        f"model.layers.{idx}.block_sparse_moe.experts": experts
        for idx, routed in enumerate(model_config.pretrained_config.text_config.moe_layer_freq)
        if routed
    }
    target = routing.route(model_config, llm_args, _SM107)
    assert target.__name__ == "ModelingV2MiniMaxM31FlashNvfp4Sm107Dep"


_LAYER = 3
_PREFIX = f"language_model.model.layers.{_LAYER}.block_sparse_moe"


@pytest.mark.parametrize(
    "bias_key", ["e_score_correction_bias", "gate.e_score_correction_bias"], ids=["moe", "gate"]
)
def test_experts_and_router_rows_move_to_their_slots(bias_key):
    """Slot `s` of a placed layer holds expert `SLOT_EXPERTS[layer][s]` in the expert weights and router rows, with
    the score-correction bias stored beside the gate or inside it."""
    weights = {
        f"{_PREFIX}.experts.{expert}.{tensor}": torch.full((2,), float(expert))
        for expert in range(expert_placement.NUM_EXPERTS)
        for tensor in ("w1.weight", "w2.weight_scale")
    }
    experts = torch.arange(expert_placement.NUM_EXPERTS, dtype=torch.float32)
    weights[f"{_PREFIX}.gate.weight"] = experts.unsqueeze(1).repeat(1, 4)
    weights[f"{_PREFIX}.{bias_key}"] = experts.clone()
    weights["language_model.model.layers.0.mlp.gate_up_proj.weight"] = torch.zeros(3)
    count = len(weights)

    order = [float(e) for e in expert_placement.SLOT_EXPERTS[_LAYER]]
    placed = expert_placement.permute_expert_weights(weights)
    for slot, expert in enumerate(order):
        for tensor in ("w1.weight", "w2.weight_scale"):
            assert placed[f"{_PREFIX}.experts.{slot}.{tensor}"][0].item() == expert
    assert placed[f"{_PREFIX}.gate.weight"][:, 0].tolist() == order
    assert placed[f"{_PREFIX}.{bias_key}"].tolist() == order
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


def test_producer_takes_the_layer_operands_in_order():
    layer = _attention_layer()
    producer.resolve(layer)
    kv_quant_scale, static_args = layer.__dict__[producer._ARGS_ATTR]
    assert kv_quant_scale is layer.qkv_proj.inv_kv_scales
    assert static_args[:6] == (64, 4, 4, 128, 64, 1e-6)
    for got, norm in zip(
        static_args[6:10], (layer.q_norm, layer.k_norm, layer.index_q_norm, layer.index_k_norm)
    ):
        assert got is norm.weight
    assert static_args[10] is layer.rotary_emb.rotary_cos_sin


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


def test_private_directory_is_reused_when_owned_and_private(tmp_path, monkeypatch):
    monkeypatch.setattr(private_files.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.delenv("FLASHINFER_WORKSPACE_BASE", raising=False)
    first = private_files.private_directory("dep4ctx_test", "build")
    assert stat.S_IMODE(os.lstat(first).st_mode) == 0o700
    assert private_files.private_directory("dep4ctx_test", "build") == first


def test_private_directory_refuses_a_group_writable_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(private_files.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.delenv("FLASHINFER_WORKSPACE_BASE", raising=False)
    root = tmp_path / f"dep4ctx_test-{os.getuid()}"
    root.mkdir(mode=0o700)
    os.chmod(root, 0o770)
    with pytest.raises(private_files.UnsafeBuildDirectoryError, match="writable by its group"):
        private_files.private_directory("dep4ctx_test")


def test_private_directory_refuses_a_link(tmp_path, monkeypatch):
    monkeypatch.setattr(private_files.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.delenv("FLASHINFER_WORKSPACE_BASE", raising=False)
    target = tmp_path / "elsewhere"
    target.mkdir(mode=0o700)
    (tmp_path / f"dep4ctx_test-{os.getuid()}").symlink_to(target)
    with pytest.raises(private_files.UnsafeBuildDirectoryError, match="not a directory"):
        private_files.private_directory("dep4ctx_test")

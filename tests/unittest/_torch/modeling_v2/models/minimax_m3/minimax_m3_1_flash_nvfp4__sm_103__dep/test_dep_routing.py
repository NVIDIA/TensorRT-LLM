# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which deployments the MiniMax-M3.1-Flash routing gives the sm_103 DEP16 / DEP32 generation ModelCore, CPU only.

The ModelCore takes one attention-DP group over 16 or 32 GB300 ranks with the experts split over all of them on the
MegaMoE CuTe DSL backend, an NVFP4 KV cache with an NVFP4 index-K cache and the fused QKV and index projection, a
KV cache transceiver on the generation server of a disaggregated deployment (the `TRTLLM_DISAGG_ROLE` that
`trtllm-serve --server_role` publishes), and the standalone MiniMax DSpark drafter at 7 draft tokens. Any other
deployment of that topology on sm_103 is refused with the unmet requirement, and sm_107 keeps its own DEP route. The
ModelCore modules are stubbed: this checks the decision, not that the modeling code imports on this host.
"""

import json
import sys
import types
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm.llmapi.llm_args import (
    DSparkDecodingConfig,
    MiniMaxM3SparseAttentionConfig,
    NGramDecodingConfig,
    TorchLlmArgs,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only

_FAMILY = "tensorrt_llm._torch.modeling_v2.models.minimax_m3"
_SM103 = (10, 3)
_SM107 = (10, 7)
_TARGETS = {
    "sm103_dep": (
        "minimax_m3_1_flash_nvfp4__sm_103__dep",
        "ModelingV2MiniMaxM31FlashNvfp4Sm103Dep",
    ),
    "sm107_dep": (
        "minimax_m3_1_flash_nvfp4__sm_107__dep",
        "ModelingV2MiniMaxM31FlashNvfp4Sm107Dep",
    ),
}
_SHAPE_FIELDS = (
    "num_hidden_layers",
    "hidden_size",
    "num_local_experts",
    "intermediate_size",
    "num_attention_heads",
    "num_key_value_heads",
)
_M31_LAYOUT = dict(
    rope_theta=10_000_000, sparse_attention_config=dict(sparse_attention_freq=[1] * 60)
)
_M31_QUANTIZATION = dict(moe_quant_algo="NVFP4", moe_quant_format="nvfp4-pack-quantized")
_DRAFTER = dict(
    architectures=["DSparkMiniMaxDraftModel"],
    model_type="dspark_minimax",
    hidden_size=6144,
    vocab_size=200064,
    num_key_value_heads=4,
    head_dim=128,
    dspark_target_layer_ids=[3, 17, 31, 45, 59],
)


def _dep(world, **overrides):
    return dict(
        dict(
            world_size=world,
            tp_size=world,
            moe_tp_size=1,
            moe_ep_size=world,
            enable_attention_dp=True,
        ),
        **overrides,
    )


@pytest.fixture
def routing(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3 import routing as module

    for directory, name in _TARGETS.values():
        stub = types.ModuleType(f"{_FAMILY}.{directory}.modeling")
        setattr(stub, name, type(name, (), {"__module__": stub.__name__}))
        monkeypatch.setitem(sys.modules, stub.__name__, stub)
    monkeypatch.setattr(module, "_quant_algo", lambda _config: QuantAlgo.MXFP8)
    monkeypatch.delenv("TRTLLM_M3_KV_POOL_ZERO_INIT", raising=False)
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
    return module


def _dspark(tmp_path, max_draft_len=7, **drafter):
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "config.json").write_text(json.dumps(dict(_DRAFTER, **drafter)))
    return DSparkDecodingConfig(max_draft_len=max_draft_len, speculative_model=str(tmp_path))


def _model_config(
    routing, mapping_kwargs, spec_config, max_num_tokens=2048, moe_max_num_tokens=None
):
    return SimpleNamespace(
        pretrained_config=SimpleNamespace(
            text_config=dict(
                zip(_SHAPE_FIELDS, routing._SHAPE), num_experts_per_tok=8, **_M31_LAYOUT
            ),
            quantization_config=_M31_QUANTIZATION,
        ),
        mapping=Mapping(**mapping_kwargs),
        spec_config=spec_config,
        quant_config=QuantConfig(kv_cache_quant_algo=None),
        max_num_tokens=max_num_tokens,
        moe_max_num_tokens=moe_max_num_tokens,
    )


def _llm_args(
    kv_dtype="nvfp4",
    backend="MEGAMOE_CUTEDSL",
    indexer_kv_dtype="nvfp4",
    fuse_qkv_index_projection=True,
    disaggregated=True,
    lora=False,
):
    kwargs = dict(
        model="/tmp/dummy_model",
        modeling_v2="require",
        kv_cache_config=dict(dtype=kv_dtype),
        moe_config=dict(backend=backend),
        sparse_attention_config=MiniMaxM3SparseAttentionConfig(
            implementation="msa",
            indexer_kv_dtype=indexer_kv_dtype,
            fuse_qkv_index_projection=fuse_qkv_index_projection,
        ),
    )
    if disaggregated:
        kwargs["cache_transceiver_config"] = dict(backend="NIXL")
    if lora:
        kwargs["lora_config"] = dict(max_lora_rank=8)
    return TorchLlmArgs(**kwargs)


@pytest.mark.parametrize("world", [16, 32])
def test_dep16_and_dep32_generation_workers_land_on_the_modelcore(routing, tmp_path, world):
    resolved = routing.route(
        _model_config(routing, _dep(world), _dspark(tmp_path)), _llm_args(), _SM103
    )
    directory, name = _TARGETS["sm103_dep"]
    assert resolved.__module__ == f"{_FAMILY}.{directory}.modeling"
    assert resolved.__name__ == name


@pytest.mark.parametrize(
    "llm_args_kwargs, speculation, reason",
    [
        (dict(backend="CUTLASS"), "dspark", "MoE backend CUTLASS, not MEGAMOE_CUTEDSL"),
        (dict(kv_dtype="fp8"), "dspark", "a KV cache other than NVFP4"),
        (dict(indexer_kv_dtype="fp8"), "dspark", "an index-K cache other than NVFP4"),
        (dict(disaggregated=False), "dspark", "not a disaggregated worker"),
        (dict(lora=True), "dspark", "LoRA adapters"),
        (dict(), "none", "no speculative decoding"),
        (dict(), "ngram", "speculative decoding NGRAM, not standalone DSpark"),
        (dict(), "dspark3", "max_draft_len 3, not 7"),
    ],
    ids=[
        "cutlass_moe",
        "fp8_kv",
        "fp8_index_k",
        "aggregated",
        "lora",
        "no_speculation",
        "ngram",
        "draft_len_3",
    ],
)
def test_other_deployments_of_the_topology_are_refused_with_the_reason(
    routing, tmp_path, llm_args_kwargs, speculation, reason
):
    spec_config = {
        "dspark": lambda: _dspark(tmp_path),
        "dspark3": lambda: _dspark(tmp_path, max_draft_len=3),
        "ngram": lambda: NGramDecodingConfig(max_draft_len=3, max_matching_ngram_size=2),
        "none": lambda: None,
    }[speculation]()
    with pytest.raises(NoTarget, match=f"sm103 DEP16 generation worker: .*{reason}"):
        routing.route(
            _model_config(routing, _dep(16), spec_config),
            _llm_args(**llm_args_kwargs),
            _SM103,
        )


@pytest.mark.parametrize(
    "max_num_tokens, moe_max_num_tokens, admitted",
    [(8192, 2048, True), (2049, None, False), (None, None, False)],
    ids=["moe_cap_2048", "max_num_tokens_2049", "uncapped"],
)
def test_a_megamoe_cap_beyond_one_router_data_cta_is_refused(
    routing, tmp_path, max_num_tokens, moe_max_num_tokens, admitted
):
    model_config = _model_config(
        routing, _dep(16), _dspark(tmp_path), max_num_tokens, moe_max_num_tokens
    )
    if admitted:
        assert routing.route(model_config, _llm_args(), _SM103).__name__ == _TARGETS["sm103_dep"][1]
        return
    with pytest.raises(NoTarget, match="sm103 DEP16 generation worker: .*at most 2048\\)"):
        routing.route(model_config, _llm_args(), _SM103)


def test_a_process_without_kv_pool_zero_init_is_refused(routing, tmp_path, monkeypatch):
    monkeypatch.setenv("TRTLLM_M3_KV_POOL_ZERO_INIT", "0")
    with pytest.raises(NoTarget, match="sm103 DEP16 generation worker: .*must be zero-initialized"):
        routing.route(_model_config(routing, _dep(16), _dspark(tmp_path)), _llm_args(), _SM103)


@pytest.mark.parametrize(
    "mapping_kwargs",
    [
        _dep(8),
        _dep(16, moe_ep_size=8, moe_tp_size=2),
        dict(world_size=16, tp_size=16, moe_tp_size=1, moe_ep_size=16),
    ],
    ids=["dep8", "ep8_tp2", "no_attention_dp"],
)
def test_other_topologies_never_land_on_the_modelcore(routing, tmp_path, mapping_kwargs):
    with pytest.raises(NoTarget) as excinfo:
        routing.route(
            _model_config(routing, mapping_kwargs, _dspark(tmp_path)), _llm_args(), _SM103
        )
    assert "sm103 DEP" not in str(excinfo.value)


def test_sm107_dep16_keeps_its_modelcore(routing, tmp_path):
    resolved = routing.route(
        _model_config(routing, _dep(16), _dspark(tmp_path)), _llm_args(), _SM107
    )
    assert resolved.__name__ == _TARGETS["sm107_dep"][1]


@pytest.mark.parametrize(
    "role, admitted",
    [("gen0", True), ("context", False), (None, False)],
    ids=["generation_alias", "context", "unnamed"],
)
def test_only_a_generation_server_is_admitted(routing, tmp_path, monkeypatch, role, admitted):
    if role is None:
        monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
    else:
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", role)
    model_config = _model_config(routing, _dep(16), _dspark(tmp_path))
    if admitted:
        assert routing.route(model_config, _llm_args(), _SM103).__name__ == _TARGETS["sm103_dep"][1]
        return
    with pytest.raises(NoTarget, match="not the generation server of a disaggregated deployment"):
        routing.route(model_config, _llm_args(), _SM103)

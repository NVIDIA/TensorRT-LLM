# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which deployments the MiniMax-M3.1-Flash routing gives the sm_103 DEP16 / DEP32 generation ModelCore, CPU only.

The ModelCore takes one attention-DP group over 16 or 32 GB300 ranks with the experts split over all of them on the
MegaMoE CuTe DSL backend, an NVFP4 KV cache with an NVFP4 index-K cache and the fused QKV and index projection, a
KV cache transceiver on the generation server of a disaggregated deployment (the `TRTLLM_DISAGG_ROLE` that
`trtllm-serve --server_role` publishes), and the standalone MiniMax DSpark drafter at 7 draft tokens. Any other
deployment of that topology on sm_103 is refused with the unmet requirement, and sm_107 keeps its own DEP route. The
ModelCores' modeling modules are stubbed: this checks the decision, not that the modeling code imports on this host.
"""

import json
import sys
import types
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep import (  # noqa: E501
        deployment,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

from tensorrt_llm._torch.modeling_v2.models.minimax_m3 import routing
from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig, NGramDecodingConfig
from tensorrt_llm.mapping import Mapping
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
_TEXT_CONFIG = dict(
    num_hidden_layers=60,
    hidden_size=6144,
    num_local_experts=128,
    intermediate_size=3072,
    num_attention_heads=64,
    num_key_value_heads=4,
    num_experts_per_tok=8,
    rope_theta=10_000_000,
    sparse_attention_config=dict(sparse_attention_freq=[1] * 60),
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


@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    """Stand-in ModelCore modules, the checkpoint's MXFP8 quantization, an NVFP4 KV cache, the generation role and
    the default MSA KV pool zero-initialization."""
    for directory, name in _TARGETS.values():
        stub = types.ModuleType(f"{_FAMILY}.{directory}.modeling")
        setattr(stub, name, type(name, (), {"__module__": stub.__name__}))
        monkeypatch.setitem(sys.modules, stub.__name__, stub)
    monkeypatch.setattr(routing, "_quant_algo", lambda _config: QuantAlgo.MXFP8)
    monkeypatch.setattr(routing, "engine_kv_cache_quant_algo", lambda *args: QuantAlgo.NVFP4)
    monkeypatch.delenv("TRTLLM_M3_KV_POOL_ZERO_INIT", raising=False)
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")


def _dspark(tmp_path, max_draft_len=7, **overrides):
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "config.json").write_text(json.dumps(_DRAFTER))
    return DSparkDecodingConfig(
        max_draft_len=max_draft_len, speculative_model=str(tmp_path), **overrides
    )


def _sparse(**overrides):
    fields = dict(implementation="msa", indexer_kv_dtype="nvfp4", fuse_qkv_index_projection=True)
    fields.update(overrides)
    return SimpleNamespace(get_kv_cache_offload_config=lambda: None, **fields)


def _model_config(
    mapping_kwargs,
    spec_config,
    moe_backend="MEGAMOE_CUTEDSL",
    max_num_tokens=2048,
    moe_max_num_tokens=None,
):
    return SimpleNamespace(
        pretrained_config=SimpleNamespace(
            text_config=SimpleNamespace(**_TEXT_CONFIG),
            quantization_config=_M31_QUANTIZATION,
        ),
        mapping=Mapping(**mapping_kwargs),
        spec_config=spec_config,
        moe_backend=moe_backend,
        moe_load_balancer=None,
        max_num_tokens=max_num_tokens,
        moe_max_num_tokens=moe_max_num_tokens,
    )


def _llm_args(sparse=None, disaggregated=True, lora=False):
    return SimpleNamespace(
        sparse_attention_config=sparse or _sparse(),
        cache_transceiver_config=SimpleNamespace(backend="NIXL") if disaggregated else None,
        lora_config=SimpleNamespace(max_lora_rank=8) if lora else None,
    )


def test_routing_reads_the_modelcore_world_sizes():
    assert routing._M31_SM103_DEP_WORLD_SIZES == deployment.WORLD_SIZES


@pytest.mark.parametrize("world", [16, 32])
def test_dep16_and_dep32_generation_workers_land_on_the_modelcore(tmp_path, world):
    resolved = routing.route(_model_config(_dep(world), _dspark(tmp_path)), _llm_args(), _SM103)
    directory, name = _TARGETS["sm103_dep"]
    assert resolved.__module__ == f"{_FAMILY}.{directory}.modeling"
    assert resolved.__name__ == name


@pytest.mark.parametrize(
    "model_config_kwargs, llm_args_kwargs, speculation, reason",
    [
        (dict(moe_backend="CUTLASS"), dict(), "dspark", "moe_backend CUTLASS, not MEGAMOE_CUTEDSL"),
        (dict(), dict(sparse=_sparse(indexer_kv_dtype="fp8")), "dspark", "indexer_kv_dtype fp8"),
        (dict(), dict(sparse=_sparse(fuse_qkv_index_projection=False)), "dspark", "fused QKV"),
        (dict(), dict(disaggregated=False), "dspark", "not the generation server"),
        (dict(), dict(lora=True), "dspark", "LoRA adapters"),
        (dict(), dict(), "none", "no speculative decoding"),
        (dict(), dict(), "ngram", "not standalone DSpark"),
        (dict(), dict(), "dspark3", "max_draft_len 3, not 7"),
        (dict(), dict(), "dspark_capped", "speculative max_concurrency"),
    ],
    ids=[
        "cutlass_moe",
        "fp8_index_k",
        "unfused_projection",
        "aggregated",
        "lora",
        "no_speculation",
        "ngram",
        "draft_len_3",
        "max_concurrency",
    ],
)
def test_other_deployments_of_the_topology_are_refused_with_the_reason(
    tmp_path, model_config_kwargs, llm_args_kwargs, speculation, reason
):
    spec_config = {
        "dspark": lambda: _dspark(tmp_path),
        "dspark3": lambda: _dspark(tmp_path, max_draft_len=3),
        "dspark_capped": lambda: _dspark(tmp_path, max_concurrency=4),
        "ngram": lambda: NGramDecodingConfig(max_draft_len=3, max_matching_ngram_size=2),
        "none": lambda: None,
    }[speculation]()
    with pytest.raises(NoTarget, match=f"sm103 DEP16 generation worker: .*{reason}"):
        routing.route(
            _model_config(_dep(16), spec_config, **model_config_kwargs),
            _llm_args(**llm_args_kwargs),
            _SM103,
        )


def test_another_kv_cache_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(routing, "engine_kv_cache_quant_algo", lambda *args: QuantAlgo.FP8)
    with pytest.raises(NoTarget, match="sm103 DEP16 generation worker: .*KV cache FP8, not NVFP4"):
        routing.route(_model_config(_dep(16), _dspark(tmp_path)), _llm_args(), _SM103)


@pytest.mark.parametrize(
    "max_num_tokens, moe_max_num_tokens, admitted",
    [(8192, 2048, True), (2049, None, False), (None, None, False)],
    ids=["moe_cap_2048", "max_num_tokens_2049", "uncapped"],
)
def test_a_megamoe_cap_beyond_one_router_data_cta_is_refused(
    tmp_path, max_num_tokens, moe_max_num_tokens, admitted
):
    model_config = _model_config(
        _dep(16),
        _dspark(tmp_path),
        max_num_tokens=max_num_tokens,
        moe_max_num_tokens=moe_max_num_tokens,
    )
    if admitted:
        assert routing.route(model_config, _llm_args(), _SM103).__name__ == _TARGETS["sm103_dep"][1]
        return
    with pytest.raises(NoTarget, match="sm103 DEP16 generation worker: .*at most 2048\\)"):
        routing.route(model_config, _llm_args(), _SM103)


def test_a_process_without_kv_pool_zero_init_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("TRTLLM_M3_KV_POOL_ZERO_INIT", "0")
    with pytest.raises(NoTarget, match="sm103 DEP16 generation worker: .*must be zero-initialized"):
        routing.route(_model_config(_dep(16), _dspark(tmp_path)), _llm_args(), _SM103)


@pytest.mark.parametrize(
    "role, admitted",
    [("gen0", True), ("context", False), (None, False)],
    ids=["generation_alias", "context", "unnamed"],
)
def test_only_a_generation_server_is_admitted(tmp_path, monkeypatch, role, admitted):
    if role is None:
        monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
    else:
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", role)
    model_config = _model_config(_dep(16), _dspark(tmp_path))
    if admitted:
        assert routing.route(model_config, _llm_args(), _SM103).__name__ == _TARGETS["sm103_dep"][1]
        return
    with pytest.raises(NoTarget, match="not the generation server of a disaggregated deployment"):
        routing.route(model_config, _llm_args(), _SM103)


@pytest.mark.parametrize(
    "mapping_kwargs",
    [
        _dep(8),
        _dep(16, moe_ep_size=8, moe_tp_size=2),
        dict(world_size=16, tp_size=16, moe_tp_size=1, moe_ep_size=16),
    ],
    ids=["dep8", "ep8_tp2", "no_attention_dp"],
)
def test_other_topologies_never_land_on_the_modelcore(tmp_path, mapping_kwargs):
    with pytest.raises(NoTarget) as excinfo:
        routing.route(_model_config(mapping_kwargs, _dspark(tmp_path)), _llm_args(), _SM103)
    assert "sm103 DEP" not in str(excinfo.value)


def test_sm107_dep16_keeps_its_route(tmp_path, monkeypatch):
    monkeypatch.setattr(routing, "_check_m31_dep", lambda model_config, text_config: None)
    resolved = routing.route(_model_config(_dep(16), _dspark(tmp_path)), _llm_args(), _SM107)
    assert resolved.__name__ == _TARGETS["sm107_dep"][1]
